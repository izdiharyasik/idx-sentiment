"""Daily run: collect → score → aggregate → write outputs → (validate) → Telegram.

python -m sentiment.run              normal daily run
python -m sentiment.run --validate   also re-run the returns check
python -m sentiment.run --no-send    skip Telegram
python -m sentiment.run --if-missing do nothing if this session already has its digest
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone

import pandas as pd

from . import aggregate, collect, config, crypto, digest, movers, report, score, validate, world

SCORED = config.DATA / "scored.jsonl"
HISTORY = config.DOCS / "history.csv"
LATEST = config.DOCS / "latest.json"
VALIDATION = config.DOCS / "validation.json"


def load_scored() -> dict[str, dict]:
    """{id: headline dict with 'result'} from earlier runs."""
    out = {}
    if SCORED.exists():
        for line in SCORED.read_text(encoding="utf-8").splitlines():
            if line.strip():
                h = json.loads(line)
                out[h["id"]] = h
    return out


def save_scored(rows: dict[str, dict], now: datetime):
    cutoff = now - timedelta(days=config.SCORED_CACHE_DAYS)
    keep = [h for h in rows.values() if datetime.fromisoformat(h["published"]) >= cutoff]
    keep.sort(key=lambda h: h["published"])
    SCORED.parent.mkdir(parents=True, exist_ok=True)
    SCORED.write_text("".join(json.dumps(h, ensure_ascii=False) + "\n" for h in keep), encoding="utf-8")


def load_history() -> pd.DataFrame:
    if HISTORY.exists():
        return pd.read_csv(HISTORY, dtype={"date": str})
    return pd.DataFrame(columns=aggregate.HISTORY_COLS)


def run_validation(history: pd.DataFrame, universe) -> dict:
    if history.empty:
        return validate.compute(history, pd.DataFrame(), pd.DataFrame())
    start = (pd.to_datetime(history["date"].min()) - pd.Timedelta(days=3)).date().isoformat()
    end = (pd.Timestamp.utcnow() + pd.Timedelta(days=1)).date().isoformat()
    opens, closes = validate.fetch_prices(sorted(universe), start, end)
    return validate.compute(history, opens, closes)


def main(argv=None, now: datetime | None = None, fetch=None, scorer=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--no-send", action="store_true")
    ap.add_argument("--if-missing", action="store_true")
    args = ap.parse_args(argv)

    now = now or datetime.now(timezone.utc)
    date = aggregate.trading_date(now)
    if args.if_missing and LATEST.exists():
        latest = json.loads(LATEST.read_text(encoding="utf-8"))
        if aggregate.already_done(latest, now):
            print(f"The digest for {date} is already done. Nothing to do.")
            return latest
    universe = collect.load_universe()

    headlines, feed_report = collect.collect(universe, now=now, **({"fetch": fetch} if fetch else {}))
    ok_feeds = sum(f["ok"] for f in feed_report)
    print(f"{len(headlines)} headlines from {ok_feeds}/{len(feed_report)} feeds")
    if ok_feeds == 0:
        sys.exit("Every feed failed. Nothing written.")

    stored = load_scored()
    cache = {k: v["result"] for k, v in stored.items() if v.get("result")}
    scorer = scorer or score.make_scorer(universe)
    fallback = score.LexiconScorer(universe) if scorer.name != "lexicon" else None
    fresh = score.score_all([h.to_dict() for h in headlines], cache, scorer, fallback)

    for h in headlines:
        d = h.to_dict()
        prior = stored.get(h.id)
        d["result"] = fresh.get(h.id) or (prior or {}).get("result")
        if prior:  # keep the first time we saw it, so a re-run doesn't age it
            d["published"] = min(d["published"], prior["published"])
        if d["result"]:
            stored[h.id] = d
    save_scored(stored, now)

    todays = [stored[h.id] for h in headlines if h.id in stored]
    snap = aggregate.snapshot(todays, universe, now)
    history = aggregate.update_history(load_history(), snap, date)
    config.DOCS.mkdir(parents=True, exist_ok=True)
    history.to_csv(HISTORY, index=False)
    sigs = aggregate.signals(history, date, universe)
    mov = aggregate.movers(sigs)

    validation = None
    if args.validate or datetime.fromisoformat(date).weekday() == 4:  # Fridays
        try:
            validation = run_validation(history, universe)
            VALIDATION.write_text(json.dumps(validation, indent=2), encoding="utf-8")
        except Exception as exc:
            print(f"Validation failed: {exc}", file=sys.stderr)
    if validation is None and VALIDATION.exists():
        validation = json.loads(VALIDATION.read_text(encoding="utf-8"))

    scorer_used = scorer.name
    if scorer.name == "claude" and fresh and all(r.get("scorer") == "lexicon" for r in fresh.values()):
        scorer_used = "lexicon (Claude failed)"
    usage = getattr(scorer, "usage", None)
    world_block = world.build(now, date)
    with_headlines = [dict(s, headlines=snap.get(s["key"], {}).get("headlines", [])) for s in sigs]
    watch = movers.build(now, date, with_headlines, world_block["news"])
    latest = report.build_latest(date, now, sigs, snap, mov, feed_report, scorer_used, usage,
                                 len(todays), validation, crypto_block=crypto.build(now, date),
                                 world_block=world_block, watch=watch)
    LATEST.write_text(json.dumps(latest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {LATEST.relative_to(config.ROOT)}: {len(latest['tickers'])} tickers, "
          f"{len(latest['sectors'])} sectors, movers: {', '.join(latest['movers']) or 'none'}")

    if not args.no_send:
        report.send_telegram(digest.telegram_text(latest, os.environ.get("PAGE_URL")))
    return latest


if __name__ == "__main__":
    main()
