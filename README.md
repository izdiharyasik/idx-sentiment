# IDX Sentiment

A daily news-sentiment engine for the Indonesia Stock Exchange. After every IDX close it reads Bahasa and English headlines, has Claude score how each one moves share prices, and publishes one number per ticker, per sector and for the market. The **change** in sentiment versus the last 5 days is the signal, not the level.

It runs on GitHub Actions with no server. It costs about **$0.30 a month** in Claude usage, because it uses Claude Haiku 5.5 at about 300 headlines a day.

```
RSS feeds ──► collect ──► score (Claude) ──► aggregate ──► docs/latest.json ──► page · Telegram · your dashboard
                                                   └──► docs/history.csv ──► validate (Fridays): does it lead returns?
```

## What's in here

| File | What it does |
|---|---|
| `universe.csv` | The 61 stocks covered, with sector and the names the press uses (BRI, Antam, Lonsum). Add rows to cover more. |
| `sentiment/config.py` | Every setting: feeds, model, windows, thresholds. |
| `sentiment/collect.py` | Fetches the feeds, cleans titles, merges syndicated copies of the same story, and tags tickers. Ticker codes only count in capitals, because BUMI, BUKA and CUAN are also ordinary words. |
| `sentiment/score.py` | Claude scores each headline from −2 to +2 for the market, each ticker and each sector, and gives an event type and a one-line "so what". It returns structured JSON, so there's no parsing guesswork. A bilingual word list takes over if there's no key or the API fails. |
| `sentiment/aggregate.py` | Gives newer headlines more weight, then computes score, shift vs the 5-day baseline, and a z-score once there are 8 days of history. |
| `sentiment/validate.py` | Every Friday it checks whether the signal led returns. Entry is at the next open (no look-ahead), and returns are measured as excess over the IHSG. The output is the rank IC, its t-stat, and the returns after strong positive or negative readings. |
| `sentiment/digest.py` | Writes the Telegram message. |
| `sentiment/report.py` | Builds `latest.json` and sends to Telegram. |
| `docs/index.html` | The daily page: market and sector cards, movers, a sortable ticker table (click a row for its headlines), the validation result and feed health. |
| `swing/screen.py` | The IDX swing screen: VCP picks with a news veto, sent to Telegram. See below. |
| `sentiment/world.py` | The World block: a global news score, five regions, and key indices and gauges. |
| `sentiment/movers.py` | Movers: stocks that already moved with the reason, early signs, and whether those signs worked. |
| `sentiment/levels.py` | Buy trigger, stop and target for the movers, and the analysts' average target. |
| `sentiment/crypto.py` | The Crypto block: BTC and ETH price and trend, a crypto news score, and the Fear & Greed index. |
| `sentiment/newsdesk.py` | The news scoring that World and Crypto share. Each keeps its own headlines and history. |
| `dashboard_client.py` | Drop it into any Streamlit dashboard: `get_sentiment("BBRI")`. |

## Set-up (about 10 minutes)

1. **Create the repo.** On github.com, click **New repository** and name it `idx-sentiment`. Choose **Public** if you want the free page and the dashboard link. Choose Private if not (see the note below).
2. **Upload the files.** Drag in everything from the unzipped folder, then click **Commit changes**. On Windows, `.github` shows normally; if it doesn't upload, use **Add file → Create new file**, name it `.github/workflows/daily.yml`, and paste the contents in.
3. **Add the secrets.** Go to **Settings → Secrets and variables → Actions → New repository secret**:
   - `ANTHROPIC_API_KEY`: from https://platform.claude.com → API keys. Set a monthly spend limit of about $5 there for peace of mind.
   - Optional, for the daily digest: `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`. You can reuse the bot from the Gen6 dashboard.
4. **Allow the bot to save results.** Go to **Settings → Actions → General → Workflow permissions** and choose **Read and write permissions**.
5. **Run it once.** In the **Actions** tab, open **Daily IDX sentiment** and click **Run workflow**. It takes 2–4 minutes.
6. **Turn on the page.** Go to **Settings → Pages**, choose **Deploy from a branch**, then branch `main` and folder `/docs`. The page is then at `https://izdiharyasik.github.io/idx-sentiment/`.

After that, it runs by itself Monday to Friday, after the IDX close. A timer outside GitHub starts it at 13:55 UK time, so the digest arrives before the US opens. GitHub's own schedule (14:40 UTC) is the fallback and can start hours late, so each run is dated by the IDX session it belongs to, and a session that already has its digest is skipped.

**Private repo?** GitHub Pages and the raw link in `dashboard_client.py` need the repo to be public on a free plan. Private still works for Telegram and for reading `docs/latest.json` in the repo.

## Using it in a dashboard

```python
from dashboard_client import get_sentiment, get_market, is_mover

s = get_sentiment("BBRI.JK")
if s:
    st.metric("News sentiment", f"{s['score']:+.2f}", f"{s['shift']:+.2f} vs 5d")
    for h in s["headlines"][:3]:
        st.caption(f"{h['score']:+d} · {h['title']} — {h['so_what']}")
```

Sentiment should be a **filter, not a trigger**. For example, skip a technical long setup when the ticker's shift is ≤ −1, or flag it for review when it's a mover. Don't buy just because news is positive: those headlines are usually already priced in.

## Swing screen (Telegram picks)

Right after the sentiment run, `swing/screen.py` runs the Swing Radar rules on IDX stocks and sends the picks to Telegram. Stockbit has no API, so you place the orders yourself.

- **Universe:** `universe.csv` plus `swing/extra_universe.txt`, about 130 names. Each one must trade at Rp 200 or more and average at least Rp 5bn a day.
- **Rules:** all 7 Stage-2 checks, beats the IHSG over 6 months, a valid VCP (vendored detector, MIT), close within −5% to +3% of the pivot, and a stop no wider than 8%.
- **Levels** are rounded to IDX tick sizes. The trigger is the pivot + 0.1%, rounded up. The stop is the final contraction low − 1%, rounded down. The target is 2R.
- **Size:** lots of 100 shares, so a stop-out costs about `RISK_IDR` (default Rp 100.000). Set the repo variables `RISK_IDR` and `MAX_POSITION_IDR` to change this.
- **News veto:** a pick is marked ⚠️ when its news score is ≤ −0.75, its sentiment fell by 1 or more, or there's a negative rights issue or legal/governance headline. **Vetoed picks are still tracked**, so the scorecard shows whether the veto actually saves money: clean vs vetoed average R.
- **Costs:** R multiples include 0.15% on the buy and 0.25% on the sell, roughly Stockbit's rates.
- **Telegram message:** today's events, then "Orders for tomorrow" (buy-stop at the trigger, the stop, the target and the lots), then the picks skipped on news, then open positions.

In Stockbit, place a buy at the trigger price only once it trades there, then set the stop right after the fill. A gap down can open below your stop, and ARB days can stop you from selling at all. Size for that.

## The Telegram digest

It's built to be read in ten seconds on a phone: a one-line verdict, up to three movers, up to three stocks to watch, a small market table, and a link to the page for everything else. The layout is in `sentiment/digest.py`. Prices of 100 or more are rounded there; the page has the exact levels.

## Movers

About 750 stocks are checked: the S&P 500, large names elsewhere (`movers_extra.csv`), and the IDX swing list.

- **Already moved:** in its market's last finished session, the stock moved at least 4% and twice its own normal day, after taking out the market's move. A 3% move on 3 times normal volume counts too. Claude gives the reason only from headlines about that stock; otherwise it says "No clear news found".
- **Early signs:** volume at least 3 times normal while the price moved less than 2%, or news sentiment that changed sharply. World news signs start after 3 days of history.
- **Do the signs work?** Each one is logged in `docs/movers.csv` and checked after 5 sessions: did it become a big move, compared with how often *any* stock in that market made one? The hit rate appears after 30 checked signs. Until then, treat them as a guess.
- **Levels:** enter just above the last session's high, stop 1.5 average daily ranges below, target twice the risk. Fixed rules on prices, not the language model. Stocks that fell, early signs down 2% or more, and stops more than 12% away get no levels. Each one is followed until target or stop, after costs. The rules are untested, so wait for that record.
- **Analysts' average target:** Yahoo's 12-month consensus, shown when at least 3 analysts cover the stock. It can lag fresh news.

## World block

- **News:** Claude scores up to 350 global headlines a day for the world market and five regions, on the same −2 to +2 scale.
- **Prices:** the last session's change for the main indices, and the VIX, US 10-year yield, dollar, gold and Brent.

World has its own files (`data/world_scored.jsonl`, `docs/world_history.csv`), so it never changes the IDX scores or the Friday returns check.

## Crypto block

- **Trend:** each coin's price, 24-hour and 7-day change, and distance from its 200-day average. The heading says *risk-on* when both coins are above that average, *risk-off* when both are below, and *mixed* otherwise. It's context, not a tested trading signal.
- **News:** Claude scores up to 120 crypto headlines a day on the same −2 to +2 scale. The shift appears after 3 days of history.
- **Mood:** the Crypto Fear & Greed index from [alternative.me](https://alternative.me/crypto/fear-and-greed-index/), 0 (extreme fear) to 100 (extreme greed).

Crypto has its own files (`data/crypto_scored.jsonl`, `docs/crypto_history.csv`), so it never changes the IDX scores. If a source fails, its line is left out and the digest still goes out. Crypto trades all week, but the digest only runs Monday to Friday. To add a coin, add it to `CRYPTO_COINS` in `config.py`.

## Reading the numbers

- **Score** is today's weighted average, from −2 to +2. Labels run from Bearish (≤ −0.75) through Neutral to Bullish (≥ +0.75).
- **Shift** is today minus the average of the previous 5 run days. Days with no news count as 0.
- **z** is the shift divided by the 20-day spread. It appears once a name has 8 days of history. A |z| of 1.5 or more makes it a **mover**.
- **Validation** shows "too early" until about 40 trading days of history exist. Don't trust any edge before then.

## Changing things

- Add stocks: add rows to `universe.csv`.
- Add feeds: edit `MARKET_FEEDS`, `THEME_FEEDS` or `PER_TICKER_SEARCH` in `config.py`. A dead feed is skipped and shown with ✗ on the page.
- Change the model: set a repository **variable** `SENTIMENT_MODEL`, for example `claude-sonnet-5-5` for sharper judgement at about 20× the cost (still a few dollars a month).
- If you change how scoring works, raise `RULES_VERSION` in `config.py`. Signals and validation then only compare like with like.

## Tests

```
pip install -r requirements.txt pytest
python -m pytest -q
```

The workflow runs the tests before every daily run, so a broken change never writes bad data.

*Educational news-sentiment screen. Not financial advice.*
