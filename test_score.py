import json
from types import SimpleNamespace

from sentiment import collect, score

U = collect.load_universe()


def heads():
    return [
        {"id": "a1", "title": "Laba BBRI naik, dividen jumbo", "tickers": ["BBRI"], "theme": None},
        {"id": "b2", "title": "Saham BUMI anjlok, asing net sell", "tickers": ["BUMI"], "theme": None},
        {"id": "c3", "title": "Harga batubara melonjak", "tickers": [], "theme": "Coal & Energy"},
    ]


def test_lexicon_direction():
    out = {r["id"]: r for r in score.LexiconScorer(U).score_batch(heads())}
    assert out["a1"]["tickers"][0]["score"] > 0
    assert out["b2"]["tickers"][0]["score"] < 0
    assert out["c3"]["sectors"][0] == {"sector": "Coal & Energy", "score": 1}


class FakeMessages:
    def __init__(self, payload, stop="end_turn"):
        self.payload, self.stop, self.kwargs = payload, stop, None

    def create(self, **kw):
        self.kwargs = kw
        return SimpleNamespace(
            stop_reason=self.stop,
            usage=SimpleNamespace(input_tokens=1000, output_tokens=200),
            content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text=json.dumps(self.payload))],
        )


def test_claude_scorer_request_and_parse():
    payload = {"items": [
        {"id": "a1", "relevant": True, "market": 1, "tickers": [{"ticker": "BBRI", "score": 2}],
         "sectors": [{"sector": "Banks", "score": 1}], "event": "earnings", "so_what": "Profit and payout beat."},
        {"id": "zz", "relevant": True, "market": 0, "tickers": [], "sectors": [], "event": "other", "so_what": ""},
    ]}
    fm = FakeMessages(payload)
    sc = score.ClaudeScorer(U, client=SimpleNamespace(messages=fm), model="claude-haiku-5-5")
    out = sc.score_batch(heads())
    assert [r["id"] for r in out] == ["a1"]            # unknown ids dropped, missing ones left for retry
    assert out[0]["scorer"] == "claude"
    kw = fm.kwargs
    assert kw["model"] == "claude-haiku-5-5"
    schema = kw["output_config"]["format"]["schema"]
    item = schema["properties"]["items"]["items"]
    assert "BBRI" in item["properties"]["tickers"]["items"]["properties"]["ticker"]["enum"]
    assert "a1 | hints: BBRI" in kw["messages"][0]["content"]
    assert sc.usage == {"input_tokens": 1000, "output_tokens": 200, "calls": 1}


def test_score_all_falls_back_on_failure():
    fm = FakeMessages({"items": []}, stop="refusal")
    sc = score.ClaudeScorer(U, client=SimpleNamespace(messages=fm))
    res = score.score_all(heads(), {"c3": {"cached": True}}, sc, score.LexiconScorer(U))
    assert set(res) == {"a1", "b2"}                    # c3 came from cache, not rescored
    assert all(r["scorer"] == "lexicon" for r in res.values())
