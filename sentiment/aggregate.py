"""Turn scored headlines into one score per ticker, per sector and for the market,
then compare today with the recent past. The change ("shift") is the signal."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta, timezone

import pandas as pd

from . import config

WIB = timezone(timedelta(hours=7))
SESSION_OPEN_HOUR, SESSION_CLOSE_HOUR = 9, 16   # IDX hours, WIB
HISTORY_COLS = ["date", "key", "kind", "score", "n", "rules"]


def trading_date(now: datetime) -> str:
    """The IDX session a run belongs to: the last weekday whose open has passed.

    GitHub often starts the 17:30 WIB run after midnight in Jakarta. Until the
    09:00 open, such a run still belongs to the session before it, and its
    signal can still be traded at that open.
    """
    t = now.astimezone(WIB)
    day = t.date() if t.hour >= SESSION_OPEN_HOUR else t.date() - timedelta(days=1)
    while day.weekday() > 4:
        day -= timedelta(days=1)
    return day.isoformat()


def already_done(latest: dict | None, now: datetime) -> bool:
    """True when this session already has a digest made after the close."""
    if not latest or latest.get("date") != trading_date(now):
        return False
    close = datetime.fromisoformat(latest["date"]).replace(hour=SESSION_CLOSE_HOUR, tzinfo=WIB)
    return datetime.fromisoformat(latest["generated_at"]) >= close


def _weight(published_iso: str, now: datetime) -> float:
    age_h = max(0.0, (now - datetime.fromisoformat(published_iso)).total_seconds() / 3600)
    return 0.5 ** (age_h / config.DECAY_HALF_LIFE_HOURS)


class _Acc:
    def __init__(self):
        self.wsum = 0.0
        self.ssum = 0.0
        self.n = 0
        self.items: list[tuple[float, dict]] = []

    def add(self, score: float, w: float, headline: dict):
        self.wsum += w
        self.ssum += w * score
        self.n += 1
        self.items.append((score, headline))

    @property
    def score(self) -> float:
        return round(self.ssum / self.wsum, 3) if self.wsum else 0.0


def snapshot(scored: list[dict], universe, now: datetime) -> dict[str, dict]:
    """scored: headline dicts with a 'result' key. Returns {key: {...}}.

    Keys are 'TICKER', 'sector:Name' and 'market'. Only headlines from the last
    24 hours count toward today.
    """
    cutoff = now - timedelta(hours=24)
    acc: dict[str, _Acc] = defaultdict(_Acc)
    for h in scored:
        r = h.get("result")
        if not r or not r.get("relevant"):
            continue
        pub = datetime.fromisoformat(h["published"])
        if pub < cutoff:
            continue
        w = _weight(h["published"], now)
        acc["market"].add(r["market"], w, h)
        sectors_hit = set()
        for t in r["tickers"]:
            if t["ticker"] not in universe:
                continue
            acc[t["ticker"]].add(t["score"], w, h)
            sec = universe[t["ticker"]].sector
            if sec not in sectors_hit:
                acc[f"sector:{sec}"].add(t["score"], w * 0.5, h)  # company news counts half for its sector
                sectors_hit.add(sec)
        for s in r["sectors"]:
            acc[f"sector:{s['sector']}"].add(s["score"], w, h)

    out = {}
    for key, a in acc.items():
        kind = "market" if key == "market" else ("sector" if key.startswith("sector:") else "ticker")
        top = sorted(a.items, key=lambda x: (-abs(x[0]), -datetime.fromisoformat(x[1]["published"]).timestamp()))[:5]
        out[key] = {
            "key": key, "kind": kind, "score": a.score, "n": a.n,
            "headlines": [{
                "title": hh["title"], "source": hh["source"], "url": hh["url"],
                "published": hh["published"], "score": sc,
                "event": hh["result"].get("event"), "so_what": hh["result"].get("so_what", ""),
            } for sc, hh in top],
        }
    return out


def update_history(history: pd.DataFrame, snap: dict[str, dict], date: str) -> pd.DataFrame:
    rows = [{"date": date, "key": k, "kind": v["kind"], "score": v["score"], "n": v["n"],
             "rules": config.RULES_VERSION} for k, v in snap.items()]
    history = history[history["date"] != date] if not history.empty else history
    new = pd.DataFrame(rows, columns=HISTORY_COLS)
    if history.empty:
        return new.sort_values(["date", "key"]).reset_index(drop=True)
    return pd.concat([history, new], ignore_index=True).sort_values(["date", "key"]).reset_index(drop=True)


def signals(history: pd.DataFrame, date: str, universe) -> list[dict]:
    """Score, shift vs baseline and z-score for every key seen today or in the window.

    Days with no news for a key count as 0 (neutral), so silence pulls the
    baseline toward neutral rather than being ignored.
    """
    if history.empty:
        return []
    h = history[history["rules"] == config.RULES_VERSION]
    dates = sorted(d for d in h["date"].unique() if d <= date)
    if date not in dates:
        return []
    window = dates[-(config.ZSCORE_WINDOW_DAYS + 1):]
    prev = [d for d in window if d < date]
    base_days = prev[-config.SHIFT_BASELINE_DAYS:]
    wide = (h[h["date"].isin(window)]
            .pivot_table(index="date", columns="key", values="score", aggfunc="last")
            .reindex(window).fillna(0.0))
    counts = (h[h["date"].isin(window)]
              .pivot_table(index="date", columns="key", values="n", aggfunc="last")
              .reindex(window).fillna(0))
    today_keys = set(h[h["date"] == date]["key"])
    out = []
    for key in wide.columns:
        series = wide[key]
        today = float(series.loc[date])
        base = float(series.loc[base_days].mean()) if base_days else 0.0
        shift = today - base
        z = None
        hist = series.loc[prev]
        if len(prev) >= config.MIN_HISTORY_FOR_Z:
            sd = float(hist.std(ddof=1))
            z = round(shift / sd, 2) if sd > 1e-9 else None
        kind = "market" if key == "market" else ("sector" if key.startswith("sector:") else "ticker")
        if key not in today_keys and abs(shift) < 0.25:
            continue  # quiet today and nothing changed: leave it out
        name = key
        sector = None
        if kind == "ticker" and key in universe:
            name = universe[key].name
            sector = universe[key].sector
        elif kind == "sector":
            name = key.split(":", 1)[1]
        out.append({
            "key": key, "kind": kind, "name": name, "sector": sector,
            "score": round(today, 3), "baseline": round(base, 3), "shift": round(shift, 3),
            "z": z, "n_today": int(counts[key].loc[date]),
            "n_window": int(counts[key].sum()),
            "days_of_history": len(prev),
        })
    out.sort(key=lambda r: (-(abs(r["z"]) if r["z"] is not None else abs(r["shift"]))))
    return out


def movers(sigs: list[dict]) -> list[dict]:
    """Tickers whose sentiment changed unusually today."""
    picks = []
    for s in sigs:
        if s["kind"] != "ticker":
            continue
        if s["z"] is not None:
            if abs(s["z"]) >= config.ALERT_Z and s["n_today"] >= 1:
                picks.append(s)
        elif (s["days_of_history"] >= config.MIN_HISTORY_FOR_SHIFT
              and abs(s["shift"]) >= 1.0 and s["n_today"] >= 2):
            picks.append(s)  # early days, before z-scores exist
    return picks[:10]


def label(score: float) -> str:
    if score >= 0.75:
        return "Bullish"
    if score >= 0.25:
        return "Leaning positive"
    if score > -0.25:
        return "Neutral"
    if score > -0.75:
        return "Leaning negative"
    return "Bearish"

