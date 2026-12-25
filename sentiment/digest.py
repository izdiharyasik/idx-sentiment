"""The Telegram message. Short on purpose: it should take ten seconds on a phone.

One verdict line, up to three movers, up to three stocks to watch, a small market
table and a link. Everything else is on the page.
"""
from __future__ import annotations

import html
import re
from datetime import date as Date

from . import levels
from .movers import MIN_CHECKED

MAX_MOVERS, MAX_WATCH = 3, 3
TABLE = ["World (VWRP)", "S&P 500", "IHSG", "Gold"]   # names from config.WORLD_INDICES and WORLD_GAUGES
REASON_CHARS = 70


def telegram_text(latest: dict, page_url: str | None = None) -> str:
    day = Date.fromisoformat(latest["date"])
    blocks = [f"<b>{day:%a} {day.day} {day:%b}</b>\n{verdict(latest)}"]
    watch = latest.get("watch")
    if watch:
        moved = sorted(watch["moved"], key=lambda r: -abs(r["ret"]))
        early = pick_watch(watch["early"])
        blocks.append("<b>MOVERS</b>")
        blocks += [_mover(r) for r in moved[:MAX_MOVERS]] or ["Nothing unusual."]
        if early:
            blocks.append("<b>WATCH</b>")
            blocks += [_early(r) for r in early]
        blocks.append(_record(watch["scorecard"]))
    elif latest["movers"]:   # the price screen failed: name the IDX news movers at least
        blocks.append("<b>WATCH</b>\nNews changed sharply: " + ", ".join(latest["movers"]))
    blocks.append(_markets(latest))
    if _word_list_used(latest):
        blocks.append("⚠️ Some news was scored with the word list, not Claude.")
    if page_url:
        more = _hidden(watch) if watch else 0
        blocks.append(f'<a href="{page_url}">{f"{more} more stocks and full details" if more else "Full details"}</a>')
    return "\n\n".join(b for b in blocks if b)


# ── verdict ──────────────────────────────────────────────────────────────────
def verdict(latest: dict) -> str:
    """One plain sentence or two, from fixed rules."""
    world, crypto, watch = latest.get("world") or {}, latest.get("crypto") or {}, latest.get("watch")
    parts = []
    stocks = (world.get("prices") or {}).get("World (VWRP)")
    if stocks:
        p = stocks["pct"]
        size = "sharply " if abs(p) >= 1.5 else ("" if abs(p) >= 0.7 else "slightly ")
        parts.append("Global stocks flat" if abs(p) < 0.2 else f"Global stocks {size}{'up' if p > 0 else 'down'}")
    if world.get("news"):
        parts.append(f"news {_mood(world['news']['market']['score'])}")
    if watch:
        n = len(watch["moved"]) + watch["more_moved"]
        parts.append(f"{n or 'no'} big mover{'' if n == 1 else 's'}")
    text = ", ".join(parts)
    text = f"{text[0].upper()}{text[1:]}." if text else ""
    trend = {"risk-on": "Crypto is in an uptrend.", "risk-off": "Crypto is in a downtrend.",
             "mixed": "Crypto is mixed."}.get(crypto.get("trend"), "")
    return f"{text} {trend}".strip()


def _mood(score: float) -> str:
    return "good" if score >= 0.25 else ("bad" if score <= -0.25 else "neutral")


# ── stocks ───────────────────────────────────────────────────────────────────
def pick_watch(early: list[dict]) -> list[dict]:
    """News first, because it says which way. Then the heaviest volume."""
    news = sorted((r for r in early if r["kind"] == "news"), key=lambda r: -abs(r["shift"]))
    volume = sorted((r for r in early if r["kind"] == "volume"), key=lambda r: -r["volume"])
    return (news[:2] + volume + news[2:])[:MAX_WATCH]


def _hidden(watch: dict) -> int:
    return (max(0, len(watch["moved"]) - MAX_MOVERS) + watch["more_moved"]
            + max(0, len(watch["early"]) - MAX_WATCH))


def _mover(r: dict) -> str:
    dot = "🟢" if r["ret"] > 0 else "🔴"
    return "\n".join([f"{dot} <b>{_name(r)}  {r['ret']:+.1f}%</b>", _short(r["reason"]) or "No clear news", *_levels(r)])


def _early(r: dict) -> str:
    if r["kind"] == "news":
        what = "good news" if r["side"] > 0 else "bad news"
    else:
        what = f"{r['volume']:.0f}x normal volume"
    if r["ret"] is not None:
        what += ", price flat" if abs(r["ret"]) < 1 else f", price {r['ret']:+.1f}%"
    return "\n".join(x for x in [f"<b>{_name(r)}</b>  {what}", _short(r["reason"]), *_levels(r)] if x)


def _levels(r: dict) -> list[str]:
    lv = r.get("levels")
    if not lv:
        return []
    entry, stop, target = (_price(lv[k], r["symbol"]) for k in ("entry", "stop", "target"))
    stop, target = (re.sub(r"^\D+", "", x) for x in (stop, target))   # one currency sign is enough
    return [f"Entry {entry} · Stop {stop} · Target {target}"]


def _price(x: float, symbol: str) -> str:
    """Rounded for reading. The page has the exact level."""
    return levels.money(x, symbol, digits=0 if x >= 100 else None)


def _name(r: dict) -> str:
    name = re.sub(r",? (Inc\.?|Corp\.?|Corporation|Company|Co\.|Ltd\.?|plc|Plc|Holdings|Group)$", "", r["name"])
    return html.escape(name)


def _short(text: str) -> str:
    text = text.strip()
    if len(text) > REASON_CHARS:
        text = text[:REASON_CHARS].rsplit(" ", 1)[0].rstrip(",;:") + "…"
    return html.escape(text)


def _record(sc: dict) -> str:
    lv = sc["levels"]
    if lv["closed"] < MIN_CHECKED:
        return f"<i>Untested ideas: {lv['closed']} of {MIN_CHECKED} results in.</i>"
    text = f"Record: {lv['target_first']:.0%} hit target, {lv['avg_r']:+.2f}R average after costs ({lv['closed']})."
    if sc["checked"] >= MIN_CHECKED:
        done = [sc[k] for k in ("news", "volume") if k in sc]
        n = sum(d["n"] for d in done)
        hit, base = (sum(d[k] * d["n"] for d in done) / n for k in ("hit", "base"))
        text += f" Watch list: {hit:.0%} made a big move, {base:.0%} for any stock."
    return f"<i>{text}</i>"


# ── markets ──────────────────────────────────────────────────────────────────
def _markets(latest: dict) -> str:
    world, crypto = latest.get("world") or {}, latest.get("crypto") or {}
    rows = [(k, world["prices"][k]["pct"]) for k in TABLE if k in (world.get("prices") or {})]
    rows += [(name, crypto["prices"][c]["chg_24h"]) for c, name in (("BTC", "Bitcoin"), ("ETH", "Ethereum"))
             if c in (crypto.get("prices") or {}) and crypto["prices"][c]["chg_24h"] is not None]
    lines = ["<b>MARKETS</b>"]
    if rows:
        wide = max(len(k) for k, _ in rows)
        lines.append("<pre>" + "\n".join(f"{html.escape(k + ' ' * (wide - len(k)))}  {v:+5.1f}%" for k, v in rows) + "</pre>")
    moods = [(name, s) for name, s in (
        ("World", (world.get("news") or {}).get("market")), ("Indonesia", latest.get("market")),
        ("Crypto", (crypto.get("news") or {}).get("market"))) if s]
    if moods:
        words = {_mood(s["score"]) for _, s in moods}
        lines.append(f"News: {words.pop()} everywhere" if len(words) == 1 and len(moods) > 1
                     else "News: " + ", ".join(f"{name} {_mood(s['score'])}" for name, s in moods))
    return "\n".join(lines) if len(lines) > 1 else ""


def _word_list_used(latest: dict) -> bool:
    desks = [((latest.get(k) or {}).get("news") or {}) for k in ("world", "crypto")]
    return latest["scorer"] != "claude" or any(d.get("fallback") for d in desks)
