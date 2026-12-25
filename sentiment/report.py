"""Outputs: latest.json (for the page and the dashboard) and the Telegram digest."""
from __future__ import annotations

import html
import os
import sys

import requests

from . import crypto, movers, world
from .aggregate import label

TELEGRAM_LIMIT = 4000   # Telegram allows 4096 characters


def build_latest(date, now, sigs, snap, mov, feed_report, scorer_name, usage, n_headlines, validation,
                 crypto_block=None, world_block=None,
                 watch=None):
    def headlines_for(key):
        return snap.get(key, {}).get("headlines", [])

    tickers = [dict(s, label=label(s["score"]), headlines=headlines_for(s["key"]))
               for s in sigs if s["kind"] == "ticker"]
    sectors = [dict(s, label=label(s["score"]), headlines=headlines_for(s["key"]))
               for s in sigs if s["kind"] == "sector"]
    market = next((s for s in sigs if s["kind"] == "market"), None)
    if market:
        market = dict(market, label=label(market["score"]), headlines=headlines_for("market"))
    return {
        "date": date,
        "generated_at": now.isoformat(timespec="seconds"),
        "scorer": scorer_name,
        "usage": usage,
        "headlines_scored": n_headlines,
        "market": market,
        "movers": [m["key"] for m in mov],
        "sectors": sectors,
        "tickers": tickers,
        "watch": watch,
        "world": world_block,
        "crypto": crypto_block,
        "feeds": feed_report,
        "validation": validation,
        "disclaimer": "Educational news-sentiment screen. Not financial advice.",
    }


def _arrow(x):
    return "🟢" if x >= 0.25 else ("🔴" if x <= -0.25 else "⚪")


def telegram_text(latest: dict, page_url: str | None = None) -> str:
    lines = [f"<b>Daily macro signal · {latest['date']}</b>"]
    lines += movers.telegram_lines(latest.get("watch"))
    lines += world.telegram_lines(latest.get("world"))
    lines.append("\n<b>🇮🇩 Indonesia (IDX)</b>")
    m = latest.get("market")
    if m:
        lines.append(f"{_arrow(m['score'])} News: {m['label']} ({m['score']:+.2f}, shift {m['shift']:+.2f})")
    secs = sorted(latest["sectors"], key=lambda s: -abs(s["shift"]))[:5]
    if secs:
        lines.append("\n<b>Sectors (biggest change)</b>")
        for s in secs:
            lines.append(f"{_arrow(s['score'])} {html.escape(s['name'])}: {s['score']:+.2f} (shift {s['shift']:+.2f})")
    by_key = {t["key"]: t for t in latest["tickers"]}
    if latest.get("watch"):
        pass  # the movers block above already lists these
    elif latest["movers"]:
        lines.append("\n<b>Movers</b>")
        for k in latest["movers"]:
            t = by_key[k]
            z = f", z {t['z']:+.1f}" if t["z"] is not None else ""
            lines.append(f"{_arrow(t['score'])} <b>{k}</b> {t['score']:+.2f} (shift {t['shift']:+.2f}{z})")
            if t["headlines"]:
                h = t["headlines"][0]
                why = f" · {html.escape(h['so_what'])}" if h.get("so_what") else ""
                lines.append(f"   └ {html.escape(h['title'][:110])}{why}")
    else:
        lines.append("\nNo unusual IDX moves today.")
    if latest["scorer"] != "claude":
        lines.append("\n⚠️ IDX news was scored with the word-list fallback, not Claude.")
    lines += crypto.telegram_lines(latest.get("crypto"))
    if page_url:
        lines.append(f'\n<a href="{page_url}">Full page</a>')
    return "\n".join(lines)


def split_message(text: str, limit: int = TELEGRAM_LIMIT) -> list[str]:
    """Telegram refuses long messages. Split between lines, so no tag is cut in half."""
    parts, size = [[]], 0
    for line in text.split("\n"):
        if parts[-1] and size + len(line) + 1 > limit:
            parts.append([])
            size = 0
        parts[-1].append(line)
        size += len(line) + 1
    return ["\n".join(p) for p in parts]


def send_telegram(text: str) -> bool:
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        print("Telegram secrets not set: skipping the digest.", file=sys.stderr)
        return False
    for part in split_message(text):
        r = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat, "text": part, "parse_mode": "HTML", "disable_web_page_preview": True},
            timeout=20,
        )
        if not r.ok:
            print(f"Telegram failed: {r.status_code} {r.text[:200]}", file=sys.stderr)
            return False
    return True
