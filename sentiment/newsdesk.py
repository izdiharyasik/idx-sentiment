"""A self-contained news score for something other than IDX (the world, crypto).

Each desk reuses the IDX tagging, scoring and aggregation, but keeps its own
feeds, headlines and history. So a desk never changes the IDX scores, their
history or the returns check, and never uses up the IDX headline limit.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from . import aggregate, collect, config, score


@dataclass
class Desk:
    name: str
    universe: dict[str, collect.Stock]
    feeds: dict[str, str]
    system: str                  # the scoring instructions for Claude
    scored: Path                 # headline cache
    history: Path                # daily scores
    max_headlines: int
    per_feed: int | None = None  # newest N per feed, so one busy feed can't crowd out the rest


def attempt(name: str, fn):
    """Run one optional part. If it fails, say so and return None."""
    try:
        return fn()
    except Exception as exc:
        print(f"{name} failed: {exc}", file=sys.stderr)
        return None


def collect_news(desk: Desk, now: datetime, fetch=collect.fetch_feed) -> list[collect.Headline]:
    tagger = collect.TickerTagger(desk.universe)
    day_ago = (now - timedelta(hours=24)).isoformat(timespec="seconds")  # older ones wouldn't count today
    seen: dict[str, collect.Headline] = {}
    ok = 0
    for name, url in desk.feeds.items():
        try:
            items = collect.parse_feed(fetch(url), name, now, theme=desk.name)
            ok += 1
        except Exception as exc:  # one bad feed must not stop the rest
            print(f"{desk.name} feed {name} failed: {exc}", file=sys.stderr)
            continue
        items = sorted((h for h in items if h.published >= day_ago), key=lambda h: h.published, reverse=True)
        print(f"{desk.name} feed {name}: {len(items)} headlines")
        for h in items[: desk.per_feed]:
            if h.id not in seen:
                h.tickers = tagger.tag(h.title)
                seen[h.id] = h
    if not ok:
        raise RuntimeError(f"every {desk.name} feed failed")
    return sorted(seen.values(), key=lambda h: h.published, reverse=True)[: desk.max_headlines]


def load_scored(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return {h["id"]: h for h in rows}


def run(desk: Desk, now: datetime, date: str, scorer=None, fetch=collect.fetch_feed, save=True) -> dict | None:
    """Today's scores and their shift, or None when no headline was relevant."""
    stored = load_scored(desk.scored)
    headlines = [h.to_dict() for h in collect_news(desk, now, fetch)]
    scorer = scorer or score.make_scorer(desk.universe, system=desk.system)
    fallback = score.LexiconScorer(desk.universe) if scorer.name != "lexicon" else None
    fresh = score.score_all(headlines, stored, scorer, fallback)
    todays = []
    for h in headlines:
        prior = stored.get(h["id"])
        if prior:  # keep the first time we saw it, so a re-run doesn't age it
            h["published"] = min(h["published"], prior["published"])
        h["result"] = fresh.get(h["id"]) or (prior or {}).get("result")
        if h["result"]:
            stored[h["id"]] = h
            todays.append(h)

    snap = aggregate.snapshot(todays, desk.universe, now)
    history = (pd.read_csv(desk.history, dtype={"date": str}) if desk.history.exists()
               else pd.DataFrame(columns=aggregate.HISTORY_COLS))
    history = aggregate.update_history(history, snap, date)
    if save:
        cutoff = now - timedelta(days=config.SCORED_CACHE_DAYS)
        keep = sorted((h for h in stored.values() if datetime.fromisoformat(h["published"]) >= cutoff),
                      key=lambda h: h["published"])
        desk.scored.write_text("".join(json.dumps(h, ensure_ascii=False) + "\n" for h in keep), encoding="utf-8")
        history.to_csv(desk.history, index=False)

    usage = getattr(scorer, "usage", None)
    if usage:
        print(f"{desk.name} scoring: {len(fresh)} new headlines, {usage}")
    if "market" not in snap:
        return None
    sigs = [dict(s, label=aggregate.label(s["score"]), headlines=snap[s["key"]]["headlines"])
            for s in aggregate.signals(history, date, desk.universe) if s["key"] in snap]
    return {
        "market": next(s for s in sigs if s["kind"] == "market"),
        "sectors": [s for s in sigs if s["kind"] == "sector"],
        "tickers": [s for s in sigs if s["kind"] == "ticker"],
        "headlines_scored": len(todays),
        "fallback": any(h["result"].get("scorer") == "lexicon" for h in todays),
    }


# ── Telegram helpers ─────────────────────────────────────────────────────────
def dot(x: float) -> str:
    return "🟢" if x >= 0.25 else ("🔴" if x <= -0.25 else "⚪")


def shift_text(s: dict) -> str:
    """The change vs the last days, once there's a baseline to compare with."""
    return f", shift {s['shift']:+.2f}" if s["days_of_history"] >= config.MIN_HISTORY_FOR_SHIFT else ""


def top_story(s: dict) -> dict | None:
    """A cause, not a price report, and one that agrees with the direction of a clear score."""
    return next((h for h in s["headlines"] if h["score"] and h.get("event") != "price_move_only"
                 and (abs(s["score"]) < 0.25 or h["score"] * s["score"] > 0)), None)
