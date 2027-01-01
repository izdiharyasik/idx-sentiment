import json

import numpy as np
import pandas as pd
import pytest

from swing import screen


def vcp_series(n_up=220, seed=0, end="2026-12-18"):
    rng = np.random.default_rng(seed)
    path = list(np.linspace(1000, 2000, n_up))
    peak = 2000
    for depth, length in [(0.15, 30), (0.08, 20), (0.04, 14)]:
        path += list(np.linspace(peak, peak * (1 - depth), length // 2))
        path += list(np.linspace(peak * (1 - depth), peak * 0.995, length - length // 2))
    c = np.array(path) * (1 + rng.normal(0, 0.002, len(path)))
    idx = pd.bdate_range(end=end, periods=len(c))
    return pd.DataFrame({"Open": c * 0.998, "High": c * 1.005, "Low": c * 0.995, "Close": c,
                         "Volume": np.linspace(8e6, 4e6, len(c))}, index=idx)


def flat_series(price=1000.0, end="2026-12-18", n=284):
    idx = pd.bdate_range(end=end, periods=n)
    c = np.full(n, price)
    return pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c, "Volume": 1e7}, index=idx)


@pytest.mark.parametrize("price,tick", [(150, 1), (200, 2), (499, 2), (500, 5), (1995, 5), (2000, 10), (4990, 10), (5000, 25)])
def test_tick_sizes(price, tick):
    assert screen.tick_size(price) == tick


def test_rounding_respects_ticks():
    assert screen.round_up(2023.1) == 2030
    assert screen.round_down(1904.3) == 1900
    assert screen.round_up(2030) == 2030
    assert screen.round_up(487.3) == 488
    assert screen.round_down(6012) == 6000


def test_lots_and_r_multiple_with_fees():
    assert screen.lots_for(2040, 1885, risk_idr=100_000, max_pos=0) == 6      # 15,500 per lot
    assert screen.lots_for(2040, 1885, risk_idr=100_000, max_pos=5_000_000) == 6
    assert screen.lots_for(2040, 1885, risk_idr=100_000, max_pos=1_000_000) == 4
    assert screen.lots_for(2040, 2040) == 0
    r = screen.r_multiple(2000, 2200, 1900)                 # 2R gross
    assert 1.85 < r < 2.0                                   # fees shave a bit
    assert screen.r_multiple(2000, 1900, 1900) < -1.0


def test_analyse_finds_vcp_and_rounds_levels():
    a = screen.analyse("TEST", vcp_series(), 0.0)
    assert a["qualifies"] and a["valid_vcp"] and a["leader"]
    for k in ("trigger", "stop", "target"):
        assert a[k] % screen.tick_size(a[k]) == 0
    assert a["trigger"] > a["pivot"] and a["trigger"] - a["pivot"] < 0.01 * a["pivot"]
    assert a["stop"] < a["trigger"] < a["target"]
    assert a["lots"] >= 1


def test_analyse_skips_illiquid_and_penny():
    df = vcp_series()
    thin = df.assign(Volume=1000.0)
    assert screen.analyse("THIN", thin, 0.0) is None
    assert screen.analyse("PENNY", flat_series(150), 0.0) is None


SENT = {
    "GOOD": {"key": "GOOD", "label": "Leaning positive", "score": 0.5, "shift": 0.3, "headlines": [
        {"title": "Laba naik", "score": 1, "event": "earnings", "so_what": "Beat"}]},
    "BAD": {"key": "BAD", "label": "Bearish", "score": -1.2, "shift": -1.4, "headlines": [
        {"title": "Rights issue diskon besar", "score": -2, "event": "rights_issue", "so_what": "Dilution"}]},
    "RI": {"key": "RI", "label": "Neutral", "score": 0.0, "shift": 0.0, "headlines": [
        {"title": "Emiten digugat PKPU", "score": -1, "event": "legal_or_governance", "so_what": ""}]},
}


def test_news_check_vetoes():
    covered = {"GOOD", "BAD", "RI", "QUIET"}
    assert screen.news_check("GOOD", SENT, covered)["veto"] is False
    bad = screen.news_check("BAD", SENT, covered)
    assert bad["veto"] and len(bad["reasons"]) == 3
    assert screen.news_check("RI", SENT, covered)["veto"] is True
    assert screen.news_check("QUIET", SENT, covered) == {"veto": False, "text": "no news", "score": None}
    assert screen.news_check("ZZZZ", SENT, covered)["text"] == "not covered"


def res(t, **kw):
    base = {"ticker": t, "close": 2000.0, "high": 2010.0, "low": 1990.0, "qualifies": True, "breakout": False,
            "trigger": 2040.0, "stop": 1885.0, "target": 2350.0, "dist": -1.0}
    base.update(kw)
    return base


def test_tracking_lifecycle_and_veto_scorecard(tmp_path, monkeypatch):
    monkeypatch.setattr(screen, "HISTORY_FILE", tmp_path / "h.csv")
    state = {}
    checks = {"AAA": {"veto": False}, "BBB": {"veto": True, "reasons": ["news -1.20"]}}
    ev = screen.update_tracking(state, {"AAA": res("AAA"), "BBB": res("BBB")}, "2026-12-01", checks)
    assert [e["event"] for e in ev] == ["added", "added"] and state["setups"]["BBB"]["veto"] is True
    screen.append_history(ev)
    # day 2: both trigger
    ev = screen.update_tracking(state, {"AAA": res("AAA", high=2050.0), "BBB": res("BBB", high=2045.0)}, "2026-12-02", {})
    assert {e["event"] for e in ev} == {"triggered"}
    screen.append_history(ev)
    # day 3: AAA hits target, BBB stops out
    ev = screen.update_tracking(state, {"AAA": res("AAA", high=2360.0, low=2100.0),
                                        "BBB": res("BBB", low=1880.0)}, "2026-12-03", {})
    by = {e["ticker"]: e for e in ev}
    assert by["AAA"]["event"] == "target" and by["AAA"]["r_multiple"] > 1.8
    assert by["BBB"]["event"] == "stopped" and by["BBB"]["r_multiple"] < -1.0 and by["BBB"]["veto"] is True
    screen.append_history(ev)
    assert state["setups"] == {}
    sc = screen.scorecard(tmp_path / "h.csv")
    assert sc["closed"] == 2 and sc["win_rate"] == 50
    assert sc["clean"]["closed"] == 1 and sc["vetoed"]["closed"] == 1
    assert sc["clean"]["avg_r"] > 0 > sc["vetoed"]["avg_r"]


def test_drop_after_misses():
    state = {"setups": {"CCC": {"state": "watching", "first_seen": "d0", "trigger": 2040.0, "stop": 1885.0,
                                "target": 2350.0, "misses": screen.DROP_AFTER_SESSIONS - 1, "veto": False}}}
    ev = screen.update_tracking(state, {"CCC": res("CCC", qualifies=False)}, "d9", {})
    assert ev[0]["event"] == "dropped" and "CCC" not in state["setups"]


def test_main_end_to_end(tmp_path, monkeypatch):
    for name in ("STATE_FILE", "OUT_FILE", "HISTORY_FILE", "SENTIMENT_FILE"):
        monkeypatch.setattr(screen, name, tmp_path / name.lower())
    monkeypatch.setattr(screen, "DOCS", tmp_path)
    monkeypatch.setattr(screen, "DATA", tmp_path)
    (tmp_path / "sentiment_file").write_text(json.dumps({"date": "2026-12-18", "tickers": [
        dict(SENT["BAD"], key="BBRI")]}))
    prices = {"^JKSE": flat_series(7000), "BBCA": vcp_series(seed=1), "BBRI": vcp_series(seed=2),
              "PENNY": flat_series(120)}
    sent = []
    monkeypatch.setattr(screen, "send_telegram", lambda text: sent.append(text) or True)
    assert screen.main([], prices=prices) == 0
    out = json.loads((tmp_path / "out_file").read_text())
    assert out["counts"]["qualified"] == 2 and out["sentiment_status"] == "ok"
    rows = {r["ticker"]: r for r in out["rows"]}
    assert rows["BBRI"]["veto"] is True and rows["BBCA"]["veto"] is False
    msg = sent[0]
    assert "Orders for tomorrow" in msg and "<b>BBCA</b>" in msg
    assert "Skipped on news" in msg and "rights issue" in msg
    # same day again: no duplicate run
    assert screen.main([], prices=prices) == 0 and len(sent) == 1
    # a late run where Yahoo has dropped the newest bars: keep the newer results
    older = {t: df.iloc[:-1] for t, df in prices.items()}
    assert screen.main([], prices=older) == 0 and len(sent) == 1
    assert json.loads((tmp_path / "out_file").read_text())["date"] == out["date"]


def test_index_keeps_todays_bar_without_volume():
    df = pd.DataFrame({"Open": [1.0, 2.0, 3.0], "High": [1.0, 2.0, 3.0], "Low": [1.0, 2.0, 3.0],
                       "Close": [1.0, 2.0, 3.0], "Volume": [10.0, 0.0, np.nan]},
                      index=pd.to_datetime(["2026-12-22", "2026-12-23", "2026-12-28"]))
    assert len(screen.clean_bars(df, is_index=True)) == 3
    assert len(screen.clean_bars(df, is_index=False)) == 1   # a stock with no volume is suspended
