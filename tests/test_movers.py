import json
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sentiment import levels, movers, report

NOW = datetime(2026, 12, 23, 10, 50, tzinfo=timezone.utc)   # IDX closed, Europe trading, US not open
N = 100


@pytest.fixture(autouse=True)
def own_files(tmp_path, monkeypatch):
    monkeypatch.setattr(movers, "LOG", tmp_path / "movers.csv")
    monkeypatch.setattr(movers, "STATE", tmp_path / "state.json")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(movers._build, "__defaults__", (None, None, lambda symbol, close: None))   # no Yahoo calls


def series(end, last_ret=0.0, last_volume=1000.0, seed=0, n=N):
    r = np.random.default_rng(seed).normal(0, 0.01, n)
    r[-1] = last_ret
    v = np.full(n, 1000.0)
    v[-1] = last_volume
    return ohlc(1000 * np.cumprod(1 + r), v, pd.bdate_range(end=end, periods=n))


def ohlc(close, volume, index):
    c = np.asarray(close, dtype=float)
    return pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c, "Volume": volume}, index=index)


def world(end="2026-12-23", **special):
    bars = {f"S{i}.JK": series(end, seed=i) for i in range(30)}
    bars.update(special)
    uni = pd.DataFrame({"name": [s.replace(".JK", "") for s in bars], "market": "IDX"}, index=list(bars))
    return uni, bars


def test_unfinished_bar_is_dropped():
    df = series("2026-12-23")
    assert len(movers.finished(df, "IDX", NOW)) == N
    assert len(movers.finished(df, "Europe", NOW)) == N - 1
    assert len(movers.finished(series("2026-12-22"), "US", NOW)) == N


def test_moved_and_quiet_volume():
    e = "2026-12-23"
    uni, bars = world(**{"UP.JK": series(e, 0.10, 5000, 50), "VOL.JK": series(e, 0.001, 6000, 51)})
    w = movers._build(NOW, e, [], None, True, uni, bars)
    assert [r["name"] for r in w["moved"]] == ["UP"]
    assert [(r["name"], r["kind"]) for r in w["early"]] == [("VOL", "volume")]
    assert w["moved"][0]["sigmas"] > 5 and w["moved"][0]["volume"] == 5.0


def test_a_volatile_stock_on_heavy_volume_counts_as_moved():
    e = "2026-12-23"
    wild = series(e, 0.05, 5000, 50)
    wild["Close"] = 1000 * np.cumprod(1 + np.r_[np.tile([0.05, -0.05], N // 2)[:-1], 0.05])
    uni, bars = world(**{"WILD.JK": wild})
    w = movers._build(NOW, e, [], None, False, uni, bars)
    assert [r["name"] for r in w["moved"]] == ["WILD"] and abs(w["moved"][0]["sigmas"]) < movers.MOVE_SIGMAS


def test_a_market_wide_drop_is_not_thirty_movers():
    e = "2026-12-23"
    uni, bars = world()
    bars = {s: series(e, -0.06, seed=i) for i, s in enumerate(bars)}
    assert movers._build(NOW, e, [], None, False, uni, bars)["moved"] == []


def test_holiday_does_not_repeat_the_same_session_but_a_rerun_does():
    uni, bars = world(**{"UP.JK": series("2026-12-23", 0.10, seed=50)})
    run = lambda date: movers._build(NOW, date, [], None, True, uni, bars)["moved"]
    assert len(run("2026-12-23")) == 1
    assert len(run("2026-12-23")) == 1   # re-run of the same digest
    assert run("2026-12-24") == []       # IDX closed: nothing new to report


def sig(key, shift, **kw):
    return {"key": key, "kind": "ticker", "name": key, "score": shift, "shift": shift, "z": None,
            "n_today": 3, "days_of_history": 5, "headlines": [{"title": "T", "score": 2 if shift > 0 else -2,
                                                             "event": "earnings", "so_what": "Why"}], **kw}


def test_news_sign_skips_stocks_that_already_moved():
    e = "2026-12-23"
    uni, bars = world(**{"UP.JK": series(e, 0.10, seed=50)})
    w = movers._build(NOW, e, [sig("UP", 1.5), sig("S1", -1.4), sig("S2", 0.2)], {"tickers": [sig("NVDA", 1.2)]}, False, uni, bars)
    assert [(r["symbol"], r["side"]) for r in w["early"]] == [("NVDA", 1), ("S1.JK", -1)]
    assert w["early"][0]["ret"] is None and w["early"][1]["reason"] == "Why"


def test_good_news_on_a_falling_stock_gets_no_levels():
    e = "2026-12-23"
    uni, bars = world(**{"DOWN.JK": series(e, -0.025, seed=50), "FLAT.JK": series(e, -0.005, seed=51)})
    w = movers._build(NOW, e, [sig("DOWN", 1.5), sig("FLAT", 1.4)], None, False, uni, bars)
    assert {r["name"]: bool(r["levels"]) for r in w["early"]} == {"DOWN": False, "FLAT": True}


def test_results_are_checked_after_five_sessions_against_the_base_rate():
    uni, bars = world("2026-12-16", **{"VOL.JK": series("2026-12-16", 0.0, 6000, 51)})
    movers._build(datetime(2026, 12, 16, 11, tzinfo=timezone.utc), "2026-12-16", [], None, True, uni, bars)
    log = movers.load_log()
    assert list(log["symbol"]) == ["VOL.JK"] and log["big"].isna().all()
    later = {}
    for s, df in bars.items():
        days = pd.bdate_range("2026-12-17", periods=5)
        step = 0.05 if s == "VOL.JK" else 0.0
        more = ohlc(df["Close"].iloc[-1] * (1 + step) ** np.arange(1, 6), 1000.0, days)
        later[s] = pd.concat([df, more])
    w = movers._build(NOW, "2026-12-23", [], None, True, uni, later)
    log = movers.load_log()
    row = log[log["date"] == "2026-12-16"].set_index("symbol").loc["VOL.JK"]
    assert row["big"] == 1 and row["ret5"] == pytest.approx(0.276, abs=0.001)
    assert row["base_rate"] == pytest.approx(1 / 31, abs=0.001)
    assert w["scorecard"]["checked"] == 1
    assert row["result"] == "target" and w["scorecard"]["levels"]["closed"] == 1


def test_reasons_only_when_the_news_has_one():
    rows = [{"symbol": s, "name": s, "market": "US", "ret": 9.0, "day": "2026-12-22", "kind": "moved", "reason": ""} for s in "AB"]
    sent = {}
    def create(**kw):
        sent.update(kw)
        items = [{"id": "A", "found": True, "reason": "Beat earnings"}, {"id": "B", "found": False, "reason": "maybe"}]
        return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text=json.dumps({"items": items}))])
    feed = lambda url: (b'<rss version="2.0"><channel><item><title>A long enough headline here</title>'
                        b'<pubDate>Tue, 22 Dec 2026 12:00:00 GMT</pubDate></item></channel></rss>')
    movers.add_reasons(rows, NOW, client=SimpleNamespace(messages=SimpleNamespace(create=create)), fetch=feed)
    assert [r["reason"] for r in rows] == ["Beat earnings", ""]
    assert "2026-12-22 A long enough headline here" in sent["messages"][0]["content"]


def test_message_replaces_the_old_idx_list_and_falls_back_to_it():
    t = dict(sig("INCO", 1.2), sector="Metals")
    latest = {"date": "2026-12-23", "market": None, "sectors": [], "tickers": [t], "movers": ["INCO"], "scorer": "claude"}
    assert "<b>Movers</b>" in report.telegram_text(latest)      # the movers screen failed
    e = "2026-12-23"
    uni, bars = world(**{"UP.JK": series(e, 0.10, seed=50)})
    watch = movers._build(NOW, e, [], None, False, uni, bars)
    text = report.telegram_text(dict(latest, watch=watch))
    assert "<b>Movers</b>" not in text and "<b>UP</b> (IDX) Rp " in text and "+10.0%" in text and "🎯 Entry above Rp" in text and "No clear news found" in text
    assert "Unproven: 0 of 30" in text


def test_scorecard_shows_the_base_rate_once_there_is_enough():
    w = {"moved": [], "early": [], "more_moved": 0, "stocks_checked": 700,
         "scorecard": {"logged": 50, "levels": {"closed": 31, "expired": 2, "target_first": 0.4, "avg_r": 0.15}, "checked": 40, "news": {"n": 40, "hit": 0.3, "base": 0.09}}}
    text = "\n".join(movers.telegram_lines(w))
    assert "news 30% vs 9% for any stock (40)" in text
    assert "40% hit target, average +0.15R after costs (31 finished)" in text


def test_extra_list_has_known_markets_and_no_repeats():
    d = pd.read_csv(movers.config.MOVERS_EXTRA_CSV)
    assert set(d["market"]) <= set(movers.FINAL_HOUR) and d["symbol"].is_unique
