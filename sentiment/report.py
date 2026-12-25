"""Outputs: latest.json (for the page and the dashboard) and sending to Telegram. The message itself is in digest.py."""
from __future__ import annotations

import os
import sys

import requests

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
