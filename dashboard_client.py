"""Drop this file into any Streamlit dashboard (Gen6, Gen8, swing tools) to read
the daily sentiment without running any of the scoring yourself.

    from dashboard_client import get_sentiment
    s = get_sentiment("BBRI")   # None if BBRI had no news recently
    if s: st.metric("News sentiment", f"{s['score']:+.2f}", f"{s['shift']:+.2f} vs 5d")
"""
import json
import time
import urllib.request

# Change USER if the repo lives elsewhere. The repo must be public for this URL.
URL = "https://raw.githubusercontent.com/izdiharyasik/idx-sentiment/main/docs/latest.json"
_cache = {"t": 0.0, "data": None}


def load(ttl_seconds: int = 900) -> dict | None:
    if _cache["data"] is not None and time.time() - _cache["t"] < ttl_seconds:
        return _cache["data"]
    try:
        with urllib.request.urlopen(URL, timeout=10) as r:
            _cache["data"] = json.loads(r.read().decode("utf-8"))
            _cache["t"] = time.time()
    except Exception:
        pass  # keep the last good copy; sentiment is context, never a blocker
    return _cache["data"]


def get_sentiment(ticker: str) -> dict | None:
    """{'score', 'shift', 'z', 'label', 'n_today', 'headlines', ...} or None.
    Accepts 'BBRI' or 'BBRI.JK'."""
    data = load()
    if not data:
        return None
    t = ticker.upper().replace(".JK", "")
    return next((x for x in data["tickers"] if x["key"] == t), None)


def get_sector(sector: str) -> dict | None:
    data = load()
    if not data:
        return None
    return next((x for x in data["sectors"] if x["name"].lower() == sector.lower()), None)


def get_market() -> dict | None:
    data = load()
    return data.get("market") if data else None


def is_mover(ticker: str) -> bool:
    data = load()
    return bool(data) and ticker.upper().replace(".JK", "") in data["movers"]
