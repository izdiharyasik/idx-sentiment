from datetime import datetime, timedelta, timezone

import pandas as pd

from sentiment import aggregate, collect, config

U = collect.load_universe()
NOW = datetime(2026, 12, 21, 10, 30, tzinfo=timezone.utc)


def h(id_, hours_ago, tickers=(), sectors=(), market=0, relevant=True):
    return {
        "id": id_, "title": f"headline {id_}", "source": "S", "url": "u",
        "published": (NOW - timedelta(hours=hours_ago)).isoformat(timespec="seconds"),
        "result": {"relevant": relevant, "market": market, "event": "other", "so_what": "",
                   "tickers": [{"ticker": t, "score": s} for t, s in tickers],
                   "sectors": [{"sector": n, "score": s} for n, s in sectors]},
    }


def test_snapshot_weights_and_filters():
    snap = aggregate.snapshot([
        h("1", 1, tickers=[("BBRI", 2)], market=1),
        h("2", 20, tickers=[("BBRI", -2)]),             # older: weighs less
        h("3", 30, tickers=[("BBRI", -2)]),             # outside 24h: ignored
        h("4", 2, relevant=False, tickers=[("BBCA", 2)]),
        h("5", 2, sectors=[("Coal & Energy", 2)]),
    ], U, NOW)
    assert snap["BBRI"]["n"] == 2 and snap["BBRI"]["score"] > 0
    assert "BBCA" not in snap
    assert snap["sector:Coal & Energy"]["score"] == 2
    assert snap["sector:Banks"]["n"] == 2              # company news feeds its sector
    assert snap["BBRI"]["headlines"][0]["published"] > snap["BBRI"]["headlines"][1]["published"]


def test_history_upsert_and_signals():
    hist = pd.DataFrame(columns=aggregate.HISTORY_COLS)
    dates = pd.bdate_range("2026-11-02", periods=12).strftime("%Y-%m-%d").tolist()
    for i, d in enumerate(dates[:-1]):
        hist = aggregate.update_history(hist, {"BBRI": {"kind": "ticker", "score": 0.1 * (i % 3 - 1), "n": 1}}, d)
    today = dates[-1]
    snap = {"BBRI": {"kind": "ticker", "score": 1.8, "n": 4}, "market": {"kind": "market", "score": 0.2, "n": 9}}
    hist = aggregate.update_history(hist, snap, today)
    hist = aggregate.update_history(hist, snap, today)  # re-run same day: no duplicates
    assert (hist["date"] == today).sum() == 2
    sigs = {s["key"]: s for s in aggregate.signals(hist, today, U)}
    b = sigs["BBRI"]
    assert b["shift"] > 1.5 and b["z"] is not None and b["z"] > config.ALERT_Z
    assert aggregate.movers(list(sigs.values()))[0]["key"] == "BBRI"
    assert sigs["market"]["z"] is None              # flat history: no z, falls back to the shift rule


def test_signals_early_days_use_shift_rule():
    hist = pd.DataFrame(columns=aggregate.HISTORY_COLS)
    first = aggregate.update_history(hist, {"PTBA": {"kind": "ticker", "score": -1.5, "n": 3}}, "2026-12-21")
    assert aggregate.movers(aggregate.signals(first, "2026-12-21", U)) == []   # day 1: no baseline, no movers
    for d in ["2026-12-14", "2026-12-15", "2026-12-16"]:
        hist = aggregate.update_history(hist, {"market": {"kind": "market", "score": 0.0, "n": 5}}, d)
    hist = aggregate.update_history(hist, {"PTBA": {"kind": "ticker", "score": -1.5, "n": 3}}, "2026-12-21")
    sigs = aggregate.signals(hist, "2026-12-21", U)
    assert next(s for s in sigs if s["key"] == "PTBA")["z"] is None
    assert [m["key"] for m in aggregate.movers(sigs)] == ["PTBA"]


def test_trading_date_is_the_session_a_run_belongs_to():
    def day(*utc):
        return aggregate.trading_date(datetime(*utc, tzinfo=timezone.utc))
    assert day(2026, 12, 22, 10, 30) == "2026-12-22"   # on time, 17:30 WIB
    assert day(2026, 12, 22, 17, 43) == "2026-12-22"   # 7 hours late, already the 23rd in Jakarta
    assert day(2026, 12, 23, 2, 0) == "2026-12-23"     # 09:00 WIB: a new session has opened
    assert day(2026, 12, 18, 18, 0) == "2026-12-18"    # Friday's run, late on Saturday morning WIB
    assert day(2026, 12, 20, 23, 45) == "2026-12-18"   # Monday 06:45 WIB, before the open


def test_already_done_only_after_the_close():
    late = datetime(2026, 12, 22, 17, 43, tzinfo=timezone.utc)
    done = {"date": "2026-12-22", "generated_at": "2026-12-22T10:52:00+00:00"}
    assert aggregate.already_done(done, late)
    assert not aggregate.already_done(dict(done, generated_at="2026-12-22T05:00:00+00:00"), late)  # midday run
    assert not aggregate.already_done(dict(done, date="2026-12-21"), late)
    assert not aggregate.already_done(None, late)
