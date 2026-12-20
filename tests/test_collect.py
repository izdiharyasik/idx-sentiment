from datetime import datetime, timezone
from pathlib import Path

from sentiment import collect

FIX = Path(__file__).parent / "fixtures" / "google_news.xml"
NOW = datetime(2026, 12, 21, 10, 30, tzinfo=timezone.utc)


def universe():
    return collect.load_universe()


def test_parse_drops_old_and_splits_source():
    items = collect.parse_feed(FIX.read_bytes(), "test", NOW)
    titles = [h.title for h in items]
    assert not any("lama sekali" in t for t in titles)          # older than 36h
    assert "Laba BBRI Naik 12%, Dividen Jumbo Menanti Investor" in titles
    first = next(h for h in items if h.title.startswith("Laba BBRI"))
    assert first.source == "Kontan"


def test_tagger_caps_only_codes_and_names():
    tg = collect.TickerTagger(universe())
    assert tg.tag("Saham BUMI Anjlok") == ["BUMI"]
    assert tg.tag("Bumi makin panas tahun ini") == []             # ordinary word
    assert tg.tag("Kami buka toko baru") == []                    # 'buka' = open
    assert "BSDE" in tg.tag("Bumi Serpong Damai raih rekor")
    assert "BBRI" in tg.tag("Kredit BRI tumbuh 10%")
    assert tg.tag("bri is not a code in lowercase") == []
    assert "SMGR" in tg.tag("SIG targetkan ekspor semen naik")


def test_collect_dedupes_and_reports_dead_feeds():
    content = FIX.read_bytes()
    calls = {"n": 0}

    def fake_fetch(url):
        calls["n"] += 1
        if calls["n"] == 1:
            raise IOError("404 dead feed")
        return content

    heads, report = collect.collect(universe(), now=NOW, fetch=fake_fetch)
    assert report[0]["ok"] is False and "dead feed" in report[0]["error"]
    assert all(r["ok"] for r in report[1:])
    ids = [h.id for h in heads]
    assert len(ids) == len(set(ids))
    assert sum(1 for h in heads if h.title.startswith("Laba BBRI")) == 1   # syndicated copy merged
    coal = next(h for h in heads if "Batubara" in h.title)
    assert coal.theme is not None                                         # came via a theme feed too
