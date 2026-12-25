from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import pandas as pd
import pytest

from sentiment import collect, config, newsdesk, report, world

NOW = datetime(2026, 12, 28, 10, 50, tzinfo=timezone.utc)


def rss(items):
    body = "".join(f"<item><title>{t}</title><link>https://x.test</link><pubDate>"
                   f"{format_datetime(NOW - timedelta(hours=h))}</pubDate></item>" for t, h in items)
    return f'<rss version="2.0"><channel>{body}</channel></rss>'.encode()


@pytest.fixture(autouse=True)
def own_files(tmp_path, monkeypatch):
    monkeypatch.setattr(world.DESK, "scored", tmp_path / "scored.jsonl")
    monkeypatch.setattr(world.DESK, "history", tmp_path / "history.csv")


class Scorer:
    name = "claude"

    def score_batch(self, batch):
        return [{"id": h["id"], "relevant": True, "market": 1,
                 "tickers": [{"ticker": t, "score": 2} for t in h["tickers"]],
                 "sectors": [{"sector": "Japan", "score": -1}], "event": "earnings",
                 "so_what": "Beat", "scorer": "claude"} for h in batch]


def test_universe_regions_match_the_digest():
    assert {s.sector for s in world.DESK.universe.values()} == set(config.WORLD_REGIONS)


def test_tagger_finds_global_names():
    tag = collect.TickerTagger(world.DESK.universe).tag
    assert tag("Nvidia and Samsung sign a chip deal with TSMC") == ["NVDA", "TSM", "005930.KS"]
    assert tag("New metadata rules for banks") == []


def test_busy_feed_cannot_crowd_out_the_rest(monkeypatch):
    monkeypatch.setattr(world.DESK, "feeds", {"busy": "a", "quiet": "b"})
    monkeypatch.setattr(world.DESK, "per_feed", 3)
    pages = {"a": rss([(f"Busy headline number {i} today", 1) for i in range(50)]),
             "b": rss([("A quiet headline from Japan", 20), ("A headline that is too old", 30)])}
    titles = [h.title for h in newsdesk.collect_news(world.DESK, NOW, pages.get)]
    assert len(titles) == 4 and "A quiet headline from Japan" in titles


def test_block_shows_news_regions_and_prices():
    fetch = lambda url: rss([("Nvidia beats and raises guidance", 1), ("Nvidia wins a huge new order", 2)])
    news = newsdesk.run(world.DESK, NOW, "2026-12-28", scorer=Scorer(), fetch=fetch)
    px = {"S&P 500": {"last": 7000, "change": 35, "pct": 0.5}, "US 10y": {"last": 4.21, "change": -0.03, "pct": -0.7},
          "VIX": {"last": 16.2, "change": 0.4, "pct": 2.5}}
    text = "\n".join(world.telegram_lines({"news": news, "prices": px}))
    assert "🟢 News: Bullish (+1.00)" in text                 # no shift until there's a baseline
    assert "🟢 US +2.00 · 🔴 Japan -1.00" in text
    assert "📈 S&amp;P 500 +0.5%" in text
    assert "VIX 16 (+0.4) · US 10y 4.21% (-3bp)" in text


def test_last_change_skips_missing_closes():
    idx = pd.date_range("2026-12-21", periods=4)
    r = world.last_change(pd.Series([100.0, 110.0, 99.0, float("nan")], index=idx))
    assert (r["pct"], r["day"]) == (-10.0, "2026-12-23")
    assert world.last_change(pd.Series([1.0])) is None


def test_digest_order_and_idx_survives_a_dead_world():
    latest = {"date": "2026-12-28", "market": {"score": 0.1, "shift": 0.0, "label": "Neutral"}, "sectors": [],
              "tickers": [], "movers": [], "scorer": "claude",
              "world": {"news": None, "prices": {"Nikkei": {"last": 1, "change": 0, "pct": 1.0}}}}
    text = report.telegram_text(latest)
    assert text.index("World") < text.index("Indonesia")
    dead = report.telegram_text(dict(latest, world={"news": None, "prices": {}}))
    assert "World" not in dead and "Indonesia" in dead


def test_long_digest_is_split_between_lines():
    text = "\n".join(f"<b>line {i}</b>" for i in range(1000))
    parts = report.split_message(text)
    assert len(parts) > 1 and all(len(p) <= report.TELEGRAM_LIMIT for p in parts)
    assert "\n".join(parts) == text
