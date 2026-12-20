These two files are copied unchanged from tradermonty/claude-trading-skills
(skills/vcp-screener/scripts, commit faf2219), MIT licence (see LICENSE in this folder):

- `vcp_pattern_calculator.py` finds the VCP contractions (T1, T2, ...) and the pivot
- `_price_bars.py` is a helper it imports

`swing/screen.py` feeds them free Yahoo prices (IDX .JK tickers) instead of the FMP data the original screener uses.
