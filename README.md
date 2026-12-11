# TradeJournal

A small Python backtester for crypto trading strategies on BTC, ETH, SOL and XRP, with a
paper-trading journal (`python -m cryptobt journal`) and a risk-based position-size calculator. It downloads real candles
from Binance's public API with no account or API key, tests strategies with realistic costs,
and checks them out of sample with walk-forward testing so you aren't just curve-fitting.

```
python -m cryptobt compare --interval 4h --start 2021-01-01
python -m cryptobt walkforward --symbol SOLUSDT --strategy donchian_breakout --short
python -m cryptobt size --equity 10000 --risk 1 --entry 97000 --stop 94500 --target 103000
python -m cryptobt journal add --symbol ETHUSDT --side long --entry 3400 --stop 3290 --qty 0.9 --setup "EMA pullback"
```

## What it does

| Command | Purpose |
| --- | --- |
| `fetch` | Download closed candles from Binance (paginated, rate-limit aware) into `data/` |
| `backtest` | Run one strategy and write `reports/<run>/summary.md`, `equity.png`, `trades.csv`, `stats.json` |
| `compare` | Every strategy on every symbol, side by side with buy & hold |
| `optimize` | Grid-search a strategy's parameters (in-sample, so treat the result as optimistic) |
| `walkforward` | Pick parameters on a past window, trade them on the next unseen window, repeat |
| `size` | Units to buy so that hitting your stop loses exactly X% of the account |
| `journal` | Log paper or live trades (plan, setup, emotion), close them, and review stats by setup, emotion and plan discipline |

### Strategies

| Name | Idea | Default parameters |
| --- | --- | --- |
| `ema_cross` | Trend following: long when the 20 EMA crosses above the 50 EMA | fast 20, slow 50, stop 2.5 x ATR |
| `rsi_reversion` | Mean reversion: buy RSI < 30 dips while price is above the 200 SMA | RSI 14, exit at 50, stop 2 x ATR |
| `donchian_breakout` | Turtle-style breakout of the 55-bar high, exit on the 20-bar low | stop 2 x ATR(20) |

Override any parameter with `--param fast=10 slow=100`. Add your own strategy by writing a
function in `cryptobt/strategies.py` that returns entry/exit columns and a stop distance, then
registering it in `STRATEGIES`.

## How the engine avoids fooling you

* **No look-ahead.** Signals are read on a candle's close and filled at the *next* candle's open.
  A test checks that adding future candles never changes past signals.
* **Risk-based sizing.** Each trade risks a fixed % of equity (default 1%): size = risk / stop
  distance, capped at 1x equity unless you pass `--leverage`.
* **Costs.** 0.10% fee per fill (Binance spot taker) and 5 bps slippage by default; set `--fee 0.05`
  for futures. Total fees are reported.
* **Pessimistic fills.** A gap through the stop fills at the open, not the stop price. If one candle
  touches both the stop and the target, the stop is assumed to have hit first.
* **Walk-forward testing.** `optimize` shows how good a strategy *looks*; `walkforward` shows how it
  would have done if you'd had to choose parameters without seeing the future.

### Metrics reported

Total return, CAGR, annualised volatility, Sharpe, Sortino, max drawdown, longest drawdown,
Calmar, time in market, number of trades, win rate, profit factor, average win/loss,
expectancy in R, best/worst trade in R, max consecutive losses, total fees, and buy & hold
return and drawdown for comparison. Annualisation assumes 24/7 trading (365 days).

## Setup

```bash
git clone https://github.com/hecker-go-brrr/TradeJournal && cd TradeJournal
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest            # 21 tests
python -m cryptobt compare  # downloads ~5 years of 4h candles on first run
```

No internet, or Binance blocked where you are? Add `--demo` to any data command to use
synthetic candles (clearly labelled as not real data), or pass `--csv your_file.csv` with
`time, open, high, low, close, volume` columns (for example, exported from TradingView).

## Trade journal

The journal lives in `journal/journal.csv` and opens in Excel or Google Sheets.

```bash
python -m cryptobt size --equity 10000 --risk 1 --entry 180 --stop 172 --target 196
python -m cryptobt journal add --symbol SOLUSDT --side long --entry 180 --stop 172 --qty 12.5 \
    --target 196 --setup "EMA pullback" --timeframe 4h --emotion calm --thesis "Reclaimed 50 EMA, funding neutral"
python -m cryptobt journal close 1 --exit 194 --followed-plan yes --notes "Took profit before target into resistance"
python -m cryptobt journal stats
```

`stats` splits results by setup, by emotion and by whether you followed the plan. Its purpose
is to show which setups actually make money and whether FOMO or revenge trades are what cost you.

## Related

[MarketFeeling](https://github.com/hecker-go-brrr/MarketFeeling) tracks funding, open interest and sentiment and writes a daily trade plan that pairs with this journal.

## Limitations

* Long-only by default (spot). `--short` assumes a futures or margin account; perpetual-futures
  funding payments are not modelled.
* One position at a time per run; no portfolio-level allocation across symbols.
* Candle data can't tell you the order of the high and low inside a bar, which is why stops are
  assumed to hit first.
* Past results, especially in-sample ones, do not predict future returns. This is a learning
  and research tool, not trading advice.

## Project layout

```
cryptobt/
  data.py         Binance klines download, CSV cache, synthetic demo data
  indicators.py   EMA, SMA, RSI, ATR, Donchian channels
  strategies.py   strategy signal functions + registry and parameter grids
  engine.py       bar-by-bar execution, sizing, stops, fees, slippage
  metrics.py      performance and risk statistics
  optimize.py     grid search and walk-forward testing
  report.py       markdown report and equity/drawdown chart
  journal.py      trade journal and position-size calculator
  cli.py          command-line interface
tests/            engine, sizing, fills, metrics, pagination and journal tests
```
