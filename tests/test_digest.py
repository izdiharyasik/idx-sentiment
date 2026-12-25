from sentiment import digest

SCORE = {"checked": 0, "logged": 5, "levels": {"closed": 0, "expired": 0}}


def stock(name, ret, kind="moved", **kw):
    return {"symbol": "TPR", "name": name, "market": "US", "ret": ret, "sigmas": 2.0, "volume": 3.0, "close": 130.0,
            "kind": kind, "reason": "", "levels": None, "analysts": None, **kw}


def latest(**kw):
    m = {"score": 0.0, "shift": 0.0, "label": "Neutral"}
    return {"date": "2026-12-25", "market": m, "sectors": [], "tickers": [], "movers": [], "scorer": "claude",
            "watch": {"moved": [stock("Tapestry, Inc.", 5.8, levels={"entry": 130.85, "stop": 124.12, "target": 144.31})],
                      "early": [stock("INCO", -0.8, "news", side=1, shift=1.18, reason="Nickel <plant> on track")],
                      "more_moved": 0, "scorecard": SCORE},
            "world": {"prices": {"World (VWRP)": {"pct": 0.5}, "S&P 500": {"pct": -1.7}}, "news": {"market": m, "fallback": False}},
            "crypto": {"prices": {"BTC": {"chg_24h": -0.1}}, "trend": "risk-off", "news": None}, **kw}


def test_whole_message():
    assert digest.telegram_text(latest(), "https://page.test") == """<b>Fri 25 Dec</b>
Global stocks slightly up, news neutral, 1 big mover. Crypto is in a downtrend.

<b>MOVERS</b>

🟢 <b>Tapestry  +5.8%</b>
No clear news
Entry $131 · Stop 124 · Target 144

<b>WATCH</b>

<b>INCO</b>  good news, price flat
Nickel &lt;plant&gt; on track

<i>Untested ideas: 0 of 30 results in.</i>

<b>MARKETS</b>
<pre>World (VWRP)   +0.5%
S&amp;P 500        -1.7%
Bitcoin        -0.1%</pre>
News: neutral everywhere

<a href="https://page.test">Full details</a>"""


def test_at_most_three_of_each_and_the_rest_is_linked():
    w = {"moved": [stock(f"M{i}", 5.0 + i) for i in range(5)], "more_moved": 2, "scorecard": SCORE,
         "early": [stock(f"N{i}", 0.1, "news", side=1, shift=1 + i) for i in range(3)]
         + [stock(f"V{i}", 0.1, "volume", volume=3.0 + i) for i in range(3)]}
    text = digest.telegram_text(latest(watch=w), "https://page.test")
    assert [n for n in ("M4", "M3", "M2", "M1") if n in text] == ["M4", "M3", "M2"]
    assert [n for n in ("N2", "N1", "V2", "N0", "V1") if n in text] == ["N2", "N1", "V2"]
    assert "7 big movers" in text and "7 more stocks and full details" in text


def test_missing_parts_are_left_out():
    text = digest.telegram_text(latest(watch=None, world={"prices": {}, "news": None}, crypto=None, market=None, movers=["INCO"]))
    assert "MOVERS" not in text and "MARKETS" not in text and "News changed sharply: INCO" in text
    assert digest.telegram_text(latest(watch=None, world=None, crypto=None, market=None)) == "<b>Fri 25 Dec</b>\n"


def test_record_appears_after_thirty_results():
    sc = {"checked": 40, "levels": {"closed": 31, "target_first": 0.4, "avg_r": 0.15},
          "news": {"n": 30, "hit": 0.3, "base": 0.1}, "volume": {"n": 10, "hit": 0.1, "base": 0.1}}
    assert digest._record(sc) == ("<i>Record: 40% hit target, +0.15R average after costs (31). "
                                  "Watch list: 25% made a big move, 10% for any stock.</i>")


def test_moods_are_named_when_they_differ():
    bad = {"score": -0.6, "shift": 0.0, "label": "Leaning negative"}
    assert "News: World neutral, Indonesia bad" in digest.telegram_text(latest(market=bad))


def test_long_reasons_are_cut_at_a_word():
    out = digest._short("word " * 40)
    assert out.endswith("word…") and len(out) <= digest.REASON_CHARS + 1
