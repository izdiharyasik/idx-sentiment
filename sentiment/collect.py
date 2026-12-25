"""Fetch headlines from RSS feeds, clean them, drop duplicates and tag tickers."""
from __future__ import annotations

import csv
import hashlib
import html
import re
import time
from calendar import timegm
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta, timezone

import feedparser
import requests

from . import config


@dataclass
class Stock:
    ticker: str
    sector: str
    name: str
    aliases: list[str]


@dataclass
class Headline:
    id: str
    title: str
    source: str
    feed: str
    url: str
    published: str          # ISO 8601 UTC
    tickers: list[str] = field(default_factory=list)   # rule-based tags
    theme: str | None = None                          # sector/macro theme feed

    def to_dict(self) -> dict:
        return asdict(self)


def load_universe(path=config.UNIVERSE_CSV) -> dict[str, Stock]:
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            aliases = [a.strip() for a in row["aliases"].split("|") if a.strip()]
            out[row["ticker"]] = Stock(row["ticker"], row["sector"], row["name"], aliases)
    return out


def _alias_pattern(alias: str) -> re.Pattern:
    # Short all-caps aliases (BCA, BRI, SIG) must match exactly in caps, or
    # "Bri" and "sig" in ordinary text would match. Longer names ignore case.
    flags = 0 if (alias.isupper() and len(alias) <= 5) else re.IGNORECASE
    return re.compile(rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", flags)


class TickerTagger:
    """Finds tickers in a headline by code (caps only) or company name."""

    def __init__(self, universe: dict[str, Stock]):
        self.patterns: list[tuple[str, re.Pattern]] = []
        for s in universe.values():
            # Codes like BUMI, BUKA, CUAN are also Indonesian words, so a code
            # only counts in capitals.
            self.patterns.append((s.ticker, re.compile(rf"(?<![A-Za-z0-9]){s.ticker}(?![A-Za-z0-9])")))
            for a in [s.name, *s.aliases]:
                self.patterns.append((s.ticker, _alias_pattern(a)))

    def tag(self, text: str) -> list[str]:
        found = []
        for ticker, pat in self.patterns:
            if ticker not in found and pat.search(text):
                found.append(ticker)
        return found


_SOURCE_SUFFIX = re.compile(r"\s+-\s+([^-]{2,60})$")


def clean_title(raw: str) -> tuple[str, str | None]:
    """Unescape HTML and split off Google News' ' - Source' suffix."""
    t = html.unescape(re.sub(r"<[^>]+>", "", raw or "")).strip()
    t = re.sub(r"\s+", " ", t)
    m = _SOURCE_SUFFIX.search(t)
    if m:
        return t[: m.start()].strip(), m.group(1).strip()
    return t, None


def normalise_key(title: str) -> str:
    """Key for de-duplication: the same story syndicated across sites."""
    t = re.sub(r"[^a-z0-9 ]", "", title.lower())
    return " ".join(t.split()[:12])


def headline_id(title: str) -> str:
    return hashlib.sha1(normalise_key(title).encode()).hexdigest()[:12]


def _published(entry) -> datetime | None:
    for key in ("published_parsed", "updated_parsed"):
        st = entry.get(key)
        if st:
            return datetime.fromtimestamp(timegm(st), tz=timezone.utc)
    return None


def fetch_feed(url: str, sleep=time.sleep) -> bytes:
    """GET with a polite pause for Google News and one retry on 429/5xx."""
    if "news.google.com" in url:
        sleep(config.GOOGLE_PAUSE_SECONDS)
    for attempt in range(2):
        r = requests.get(url, timeout=config.HTTP_TIMEOUT, headers={"User-Agent": config.USER_AGENT})
        if r.status_code in (429, 500, 502, 503) and attempt == 0:
            sleep(config.RETRY_WAIT_SECONDS)
            continue
        r.raise_for_status()
        return r.content
    r.raise_for_status()
    return r.content


def parse_feed(content: bytes, feed_name: str, now: datetime, theme: str | None = None,
               max_age_hours: int = config.HEADLINE_MAX_AGE_HOURS) -> list[Headline]:
    parsed = feedparser.parse(content)
    cutoff = now - timedelta(hours=max_age_hours)
    out = []
    for e in parsed.entries:
        title, src = clean_title(e.get("title", ""))
        if len(title) < 15:
            continue
        pub = _published(e) or now
        if pub < cutoff:
            continue
        source = src or (e.get("source", {}) or {}).get("title") or feed_name
        out.append(Headline(
            id=headline_id(title), title=title, source=source, feed=feed_name,
            url=e.get("link", ""), published=pub.isoformat(timespec="seconds"), theme=theme,
        ))
    return out


def all_feeds(universe: dict[str, Stock]) -> list[tuple[str, str, str | None]]:
    feeds = [(name, url, None) for name, url in config.MARKET_FEEDS.items()]
    feeds += [(f"Theme: {t}", url, t) for t, url in config.THEME_FEEDS.items()]
    for t in config.PER_TICKER_SEARCH:
        if t in universe:
            s = universe[t]
            feeds.append((f"Ticker: {t}", config.google_news(f'saham {t} OR "{s.name}"'), None))
    return feeds


def collect(universe: dict[str, Stock], now: datetime | None = None, fetch=fetch_feed):
    """Return (headlines, feed_report). feed_report says how each feed did."""
    now = now or datetime.now(timezone.utc)
    tagger = TickerTagger(universe)
    seen: dict[str, Headline] = {}
    report = []
    for name, url, theme in all_feeds(universe):
        try:
            items = parse_feed(fetch(url), name, now, theme)
            report.append({"feed": name, "ok": True, "items": len(items)})
        except Exception as exc:  # one bad feed must not stop the run
            report.append({"feed": name, "ok": False, "items": 0, "error": str(exc)[:160]})
            continue
        for h in items:
            if h.id in seen:
                # keep the theme if any copy came from a theme feed
                seen[h.id].theme = seen[h.id].theme or h.theme
                continue
            h.tickers = tagger.tag(h.title)
            seen[h.id] = h
    headlines = sorted(seen.values(), key=lambda h: h.published, reverse=True)
    return headlines[: config.MAX_HEADLINES_PER_RUN], report
