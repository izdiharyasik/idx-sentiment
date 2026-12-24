"""Score headlines with Claude, or with a small bilingual word list as a fallback.

Every scored headline gets:
  relevant      : does it matter for IDX stocks at all
  market        : -2..+2 effect on the IDX as a whole
  tickers       : [{ticker, score -2..+2}] for each stock it actually moves
  sectors       : [{sector, score -2..+2}]
  event         : one of EVENTS
  so_what       : one short line on why it matters
  scorer        : "claude" or "lexicon"
"""
from __future__ import annotations

import json
import os
import re
import sys

from . import config

EVENTS = [
    "earnings", "dividend", "buyback", "rights_issue", "m_and_a", "guidance",
    "rating_change", "regulation", "commodity_price", "macro", "flows",
    "legal_or_governance", "corporate_action_other", "price_move_only", "other",
]

SCORE = {"type": "integer", "enum": [-2, -1, 0, 1, 2]}


def _schema(tickers: list[str], sectors: list[str]) -> dict:
    item = {
        "type": "object",
        "properties": {
            "id": {"type": "string"},
            "relevant": {"type": "boolean"},
            "market": SCORE,
            "tickers": {"type": "array", "items": {
                "type": "object",
                "properties": {"ticker": {"type": "string", "enum": tickers}, "score": SCORE},
                "required": ["ticker", "score"], "additionalProperties": False}},
            "sectors": {"type": "array", "items": {
                "type": "object",
                "properties": {"sector": {"type": "string", "enum": sectors}, "score": SCORE},
                "required": ["sector", "score"], "additionalProperties": False}},
            "event": {"type": "string", "enum": EVENTS},
            "so_what": {"type": "string"},
        },
        "required": ["id", "relevant", "market", "tickers", "sectors", "event", "so_what"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"items": {"type": "array", "items": item}},
        "required": ["items"],
        "additionalProperties": False,
    }


SYSTEM = """You are an equity analyst covering the Indonesia Stock Exchange (IDX). \
You read news headlines in Bahasa Indonesia and English and judge how each one is \
likely to move share prices over the next few trading days.

Scoring scale, used for market, tickers and sectors:
 +2 clearly price-positive and material (earnings beat, big dividend, major contract, \
commodity spike for a producer)
 +1 mildly positive
  0 neutral, already known, or unclear
 -1 mildly negative
 -2 clearly price-negative and material (losses, default, suspension, fraud, rights issue \
at a deep discount, commodity crash for a producer)

Rules:
- Judge the effect on the share price, not the tone of the words. "Laba turun tapi \
di atas ekspektasi" is positive. A price that "sudah naik 30%" with no news is price_move_only, score 0.
- Headlines that only report that a stock rose or fell, with no cause, are \
event price_move_only with score 0. Do not chase price.
- Only list a ticker when the headline is about that company or clearly moves it. \
The hint list from keyword matching can be wrong (BUMI and BUKA are also ordinary words); \
drop wrong hints and add tickers the hints missed.
- Sector scores capture second-order effects: a coal price rally is +1 or +2 for \
"Coal & Energy"; a BI rate cut is positive for "Banks" and "Property".
- relevant=false for news with no plausible link to IDX stocks (sports, celebrity, \
foreign news with no Indonesian angle). Then use empty lists and 0.
- so_what: at most 18 words, in English, saying why it matters for the price.
- Return one item for every input id, in the same order."""


def _build_prompt(batch: list[dict], universe) -> str:
    lines = []
    for h in batch:
        hint = ",".join(h.get("tickers") or []) or "-"
        theme = h.get("theme") or "-"
        lines.append(f'{h["id"]} | hints: {hint} | theme: {theme} | {h["title"]}')
    roster = "; ".join(f"{s.ticker}={s.name} ({s.sector})" for s in universe.values())
    return (
        f"Coverage list (ticker=company (sector)): {roster}\n\n"
        "Headlines (id | keyword hints | feed theme | headline):\n" + "\n".join(lines)
    )


class ClaudeScorer:
    name = "claude"

    def __init__(self, universe, client=None, model: str = config.MODEL, system: str = SYSTEM):
        import anthropic  # imported here so the lexicon path needs no SDK
        self.anthropic = anthropic
        self.client = client or anthropic.Anthropic()
        self.model = model
        self.system = system
        self.universe = universe
        self.tickers = sorted(universe)
        self.sectors = sorted({s.sector for s in universe.values()})
        self.usage = {"input_tokens": 0, "output_tokens": 0, "calls": 0}

    def score_batch(self, batch: list[dict]) -> list[dict]:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=16000,
            system=[{"type": "text", "text": self.system, "cache_control": {"type": "ephemeral"}}],
            output_config={
                "effort": "low",
                "format": {"type": "json_schema", "schema": _schema(self.tickers, self.sectors)},
            },
            messages=[{"role": "user", "content": _build_prompt(batch, self.universe)}],
        )
        self.usage["calls"] += 1
        self.usage["input_tokens"] += getattr(resp.usage, "input_tokens", 0) or 0
        self.usage["output_tokens"] += getattr(resp.usage, "output_tokens", 0) or 0
        if resp.stop_reason == "refusal":
            raise RuntimeError("Claude declined this batch")
        if resp.stop_reason == "max_tokens":
            raise RuntimeError("Claude output was cut off; lower BATCH_SIZE")
        text = next(b.text for b in resp.content if b.type == "text")
        items = json.loads(text)["items"]
        by_id = {i["id"]: i for i in items}
        out = []
        for h in batch:
            r = by_id.get(h["id"])
            if r is None:
                continue
            r["scorer"] = self.name
            out.append(r)
        return out


# ── Fallback: bilingual word list ────────────────────────────────────────────
POS = [
    "naik", "menguat", "melonjak", "melesat", "meroket", "laba", "untung", "rekor",
    "dividen", "buyback", "akuisisi", "kontrak baru", "ekspansi", "tumbuh", "positif",
    "borong", "net buy", "upgrade", "beat", "surge", "jump", "rally", "record",
    "profit rises", "growth", "raises", "outperform", "bullish", "cuan",
]
NEG = [
    "turun", "melemah", "anjlok", "ambruk", "merosot", "rugi", "kerugian", "gagal bayar",
    "suspensi", "arb", "auto reject bawah", "pailit", "pkpu", "denda", "korupsi",
    "net sell", "jual bersih", "downgrade", "miss", "plunge", "slump", "loss", "default",
    "fraud", "cut", "bearish", "tekanan", "rights issue", "delisting",
]


def _count(text: str, words: list[str]) -> int:
    return sum(1 for w in words if re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", text))


class LexiconScorer:
    """Used when no API key is set, or when Claude fails. Crude on purpose."""
    name = "lexicon"

    def __init__(self, universe):
        self.universe = universe

    def score_batch(self, batch: list[dict]) -> list[dict]:
        out = []
        for h in batch:
            t = h["title"].lower()
            raw = _count(t, POS) - _count(t, NEG)
            s = max(-2, min(2, raw))
            tickers = [{"ticker": tk, "score": s} for tk in h.get("tickers") or []]
            sectors = []
            if h.get("theme") and h["theme"] in {x.sector for x in self.universe.values()}:
                sectors.append({"sector": h["theme"], "score": s})
            sectors += [{"sector": self.universe[tk].sector, "score": s}
                        for tk in h.get("tickers") or []
                        if not any(x["sector"] == self.universe[tk].sector for x in sectors)]
            out.append({
                "id": h["id"], "relevant": bool(tickers or sectors or h.get("theme")),
                "market": max(-1, min(1, s)), "tickers": tickers, "sectors": sectors,
                "event": "other", "so_what": "", "scorer": self.name,
            })
        return out


def make_scorer(universe, system: str = SYSTEM):
    if os.environ.get("ANTHROPIC_API_KEY"):
        return ClaudeScorer(universe, system=system)
    print("No ANTHROPIC_API_KEY set: using the word-list fallback.", file=sys.stderr)
    return LexiconScorer(universe)


def score_all(headlines: list[dict], cache: dict[str, dict], scorer, fallback=None) -> dict[str, dict]:
    """Score headlines not already in cache. Returns {id: result}.

    A batch that fails with Claude is scored by the fallback, so a bad day at the
    API still gives a page, marked with the scorer that was used.
    """
    todo = [h for h in headlines if h["id"] not in cache]
    results = {}
    for i in range(0, len(todo), config.BATCH_SIZE):
        batch = todo[i: i + config.BATCH_SIZE]
        try:
            scored = scorer.score_batch(batch)
        except Exception as exc:
            print(f"Scoring batch {i // config.BATCH_SIZE} failed: {exc}", file=sys.stderr)
            if fallback is None:
                continue
            scored = fallback.score_batch(batch)
        for r in scored:
            results[r["id"]] = r
    return results
