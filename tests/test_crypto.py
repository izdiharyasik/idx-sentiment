from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import pandas as pd
import pytest

from sentiment import config, crypto, newsdesk, score

NOW = datetime(2026, 12, 24, 10, 30, tzinfo=timezone.utc)


def rss(*titles):
    pub = format_datetime(NOW - timedelta(hours=2))
    items = "".join(f"<item><title>{t}</title><link>https://x.test</link><pubDate>{pub}</pubDate></item>" for t in titles)
    return f'<rss version="2.0"><channel>{items}</channel></rss>'.encode()


@pytest.fixture(autouse=True)
def own_files(tmp_path, monkeypatch):
    monkeypatch.setattr(crypto.DESK, "scored", tmp_path / "scored.jsonl")
    monkeypatch.setattr(crypto.DESK, "history", tmp_path / "history.csv")


class Scorer:
    name = "claude"

    def __init__(self):
        self.seen = []

    def score_batch(self, batch):
        self.seen += batch
        return [{"id": h["id"], "relevant": True, "market": 2,
                 "tickers": [{"ticker": t, "score": 1} for t in h["tickers"]],
                 "sectors": [], "event": "flows", "so_what": "Inflows", "scorer": "claude"} for h in batch]


def test_price_stats_uses_real_24h_and_7d_windows():
    idx = pd.date_range("2026-12-14", periods=241, freq="h", tz="UTC")
    hourly = pd.Series(100.0, index=idx)
    hourly.iloc[-1] = 110.0
    hourly.iloc[-25] = 100.0
    hourly.iloc[-169] = 88.0
    daily = pd.Series(50.0, index=pd.date_range("2026-01-01", periods=config.CRYPTO_TREND_DAYS))
    s = crypto.price_stats(hourly, daily)
    assert (s["chg_24h"], s["chg_7d"], s["vs_average"]) == (10.0, 25.0, 120.0)
    assert crypto.price_stats(hourly, daily.iloc[:50])["vs_average"] is None
    assert crypto.price_stats(pd.Series(dtype=float), daily) is None


def test_trend_needs_every_coin():
    p = lambda v: {"vs_average": v}
    assert crypto.trend({"BTC": p(5), "ETH": p(1)}) == "risk-on"
    assert crypto.trend({"BTC": p(5), "ETH": p(-1)}) == "mixed"
    assert crypto.trend({"BTC": p(-5), "ETH": p(-1)}) == "risk-off"
    assert crypto.trend({"BTC": p(5)}) is None


def test_news_scores_saves_and_reuses_cache():
    fetch = lambda url: rss("Bitcoin ETF inflows hit a new record")
    sc = Scorer()
    n = newsdesk.run(crypto.DESK, NOW, "2026-12-24", scorer=sc, fetch=fetch)
    assert (n["market"]["score"], n["market"]["n_today"], n["fallback"]) == (2.0, 1, False)
    assert {t["key"]: t["score"] for t in n["tickers"]} == {"BTC": 1.0}
    assert {"market", "BTC"} <= set(pd.read_csv(crypto.DESK.history)["key"])
    newsdesk.run(crypto.DESK, NOW, "2026-12-24", scorer=sc, fetch=fetch)
    assert len(sc.seen) == 1  # the second run paid for nothing


def test_preview_saves_nothing():
    newsdesk.run(crypto.DESK, NOW, "2026-12-24", scorer=Scorer(), fetch=lambda u: rss("Ethereum upgrade goes live today"), save=False)
    assert not crypto.DESK.scored.exists() and not crypto.DESK.history.exists()


def test_crypto_prompt_reaches_claude(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    assert score.make_scorer(crypto.COINS, system=crypto.SYSTEM).system == crypto.SYSTEM
    assert score.make_scorer(crypto.COINS).system == score.SYSTEM


def test_total_failure_leaves_the_idx_digest_alone(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("down")
    for name in ("prices", "fear_greed"):
        monkeypatch.setattr(crypto, name, boom)
    monkeypatch.setattr(newsdesk, "run", boom)
    block = crypto.build(NOW, "2026-12-24")
    assert block == {"prices": {}, "trend": None, "fear_greed": None, "news": None}
