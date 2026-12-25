"""Settings for the IDX sentiment engine. Change numbers here, not in the code."""
import os
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
DATA = ROOT / "data"
UNIVERSE_CSV = ROOT / "universe.csv"

# Bump when scoring rules change. History is kept, tagged with the version.
RULES_VERSION = 1

# Scoring model. Haiku is cheap enough to score every headline every day.
MODEL = os.environ.get("SENTIMENT_MODEL", "claude-haiku-5-5")
BATCH_SIZE = 40            # headlines per Claude call
MAX_HEADLINES_PER_RUN = 600
HEADLINE_MAX_AGE_HOURS = 36

# Aggregation
SHIFT_BASELINE_DAYS = 5    # "shift" = today vs average of the previous N days
ZSCORE_WINDOW_DAYS = 20    # std window for the z-score of the shift
MIN_HISTORY_FOR_Z = 8      # days needed before a z-score is shown
DECAY_HALF_LIFE_HOURS = 18 # newer headlines weigh more within a day
ALERT_Z = 1.5              # |z| above this goes into the "movers" list

SCORED_CACHE_DAYS = 30     # how long scored headlines are kept in data/


def google_news(query: str, lang: str = "id", days: int = 2) -> str:
    """Google News RSS search over the last days. lang: id, en (Indonesia in English) or us."""
    q = quote(f"{query} when:{days}d")
    if lang == "id":
        return f"https://news.google.com/rss/search?q={q}&hl=id&gl=ID&ceid=ID:id"
    if lang == "us":
        return f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
    return f"https://news.google.com/rss/search?q={q}&hl=en-ID&gl=ID&ceid=ID:en"


# Market-wide feeds. Each one is optional: a dead feed is logged and skipped.
# Google News site: searches reach Kontan, Bisnis and Investor Daily through one
# stable endpoint, because those sites change their own RSS paths often.
MARKET_FEEDS = {
    "CNBC Indonesia Market": "https://www.cnbcindonesia.com/market/rss",
    "Kontan (via Google)": google_news("site:kontan.co.id saham"),
    "Bisnis (via Google)": google_news("site:bisnis.com saham"),
    "Investor Daily (via Google)": google_news("site:investor.id saham"),
    "IDX disclosures (via Google)": google_news("keterbukaan informasi BEI emiten"),
    "IHSG": google_news("IHSG"),
    "IHSG (EN)": google_news("Jakarta Composite Index stocks", lang="en"),
}

# Sector and macro themes: catch news that moves a whole sector without
# naming a ticker (coal price, BI rate, rupiah).
THEME_FEEDS = {
    "Coal & Energy": google_news("harga batubara"),
    "Metals & Nickel": google_news("harga nikel smelter"),
    "Plantation (CPO)": google_news("harga CPO sawit"),
    "Banks": google_news("perbankan kredit Bank Indonesia suku bunga"),
    "Property": google_news("properti KPR saham properti"),
    "_macro": google_news("rupiah Bank Indonesia BI rate inflasi"),
}

# Per-ticker searches only for the most liquid names, to keep runs short.
PER_TICKER_SEARCH = [
    "BBCA", "BBRI", "BMRI", "BBNI", "TLKM", "ASII", "ADRO", "PTBA", "ANTM",
    "INCO", "GOTO", "UNVR", "ICBP", "BSDE", "PANI", "AMMN", "BRPT", "SMGR",
]

# World block in the Telegram digest. Stocks and their regions: world_universe.csv.
WORLD_UNIVERSE_CSV = ROOT / "world_universe.csv"
WORLD_FEEDS = {
    "CNBC": "https://www.cnbc.com/id/100003114/device/rss/rss.html",
    "CNBC World": "https://www.cnbc.com/id/100727362/device/rss/rss.html",
    "Wall Street": google_news("Wall Street stocks S&P 500 Nasdaq", lang="us"),
    "Fed & rates": google_news("Federal Reserve interest rates inflation markets", lang="us"),
    "Earnings": google_news("earnings guidance shares", lang="us"),
    "Big tech": google_news("Nvidia OR Apple OR Microsoft OR Amazon OR Alphabet OR Meta OR Tesla shares", lang="us"),
    "Chips & AI": google_news("semiconductor AI chip stocks TSMC Samsung ASML", lang="us"),
    "Europe": google_news("European stocks STOXX 600 ECB", lang="us"),
    "UK": google_news("FTSE 100 Bank of England", lang="us"),
    "China & HK": google_news("China stocks Hang Seng economy", lang="us"),
    "Japan": google_news("Nikkei Bank of Japan yen", lang="us"),
    "Korea & Taiwan": google_news("KOSPI Taiwan stocks", lang="us"),
    "Trade & geopolitics": google_news("tariffs OR sanctions global markets", lang="us"),
    "Oil & gold": google_news("oil prices OPEC gold", lang="us"),
}
WORLD_REGIONS = ["US", "Europe", "China & HK", "Japan", "Korea & Taiwan"]
WORLD_PER_FEED = 25
WORLD_MAX_HEADLINES = 350
WORLD_INDICES = {  # name: Yahoo symbol
    "World (VWRP)": "VWRP.L", "S&P 500": "^GSPC", "Nasdaq": "^IXIC", "Europe 600": "^STOXX",
    "Nikkei": "^N225", "Hang Seng": "^HSI",
    "IHSG": "^JKSE",
}
WORLD_GAUGES = {
    "VIX": "^VIX", "US 10y": "^TNX", "Dollar": "DX-Y.NYB", "Gold": "GC=F", "Brent": "BZ=F",
}

# Movers: price and volume screen. Thresholds are at the top of sentiment/movers.py.
SP500_CSV = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
MOVERS_EXTRA_CSV = ROOT / "movers_extra.csv"            # large names outside the S&P 500
IDX_EXTRA_FILE = ROOT / "swing" / "extra_universe.txt"  # on top of universe.csv

# Crypto block in the Telegram digest. Coins need a Yahoo "<CODE>-USD" symbol.
CRYPTO_COINS = {  # code: (name, other names the press uses)
    "BTC": ("Bitcoin", []),
    "ETH": ("Ethereum", ["Ether"]),
}
CRYPTO_FEEDS = {
    "CoinDesk (via Google)": google_news("site:coindesk.com", lang="en"),  # its own RSS blocks GitHub (429)
    "Cointelegraph": "https://cointelegraph.com/rss",
    "Bitcoin (EN)": google_news("bitcoin", lang="en"),
    "Ethereum (EN)": google_news("ethereum", lang="en"),
    "Kripto Indonesia": google_news("kripto OJK bitcoin"),
}
CRYPTO_MAX_HEADLINES = 120   # separate from the IDX limit above
CRYPTO_TREND_DAYS = 200      # above this average = uptrend
FEAR_GREED_URL = "https://api.alternative.me/fng/?limit=1"
FEAR_GREED_SOURCE = "https://alternative.me/crypto/fear-and-greed-index/"

HTTP_TIMEOUT = 20
GOOGLE_PAUSE_SECONDS = 1.5   # Google News rate-limits bursts (429)
RETRY_WAIT_SECONDS = 20
MIN_HISTORY_FOR_SHIFT = 3    # no "movers" until a baseline exists
USER_AGENT = "Mozilla/5.0 (compatible; idx-sentiment/1.0)"
