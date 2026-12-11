"""Command-line interface: python -m cryptobt <command> --help"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from . import data, engine, journal, metrics, optimize, report, strategies

DEFAULT_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT"]


# ---------------------------------------------------------------- helpers
def _parse_params(pairs: list[str] | None) -> dict:
    params = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit(f"--param expects key=value, got {pair!r}")
        k, v = pair.split("=", 1)
        try:
            num = float(v)
            params[k] = int(num) if num.is_integer() and "." not in v else num
        except ValueError:
            params[k] = v
    return params


def load_candles(symbol: str, args) -> tuple[pd.DataFrame, str]:
    """Synthetic data with --demo, a CSV with --csv, else the cache (downloading if needed)."""
    if args.demo:
        seed = sum(map(ord, symbol))
        return data.synthetic_ohlcv(interval=args.interval, seed=seed), (
            "**Data: SYNTHETIC demo candles (random walk), not real market data.**")
    if getattr(args, "csv", None):
        df = data.load_csv(args.csv)
        note = f"Data: {args.csv}"
    else:
        path = data.cache_path(args.data_dir, symbol, args.interval)
        if path.exists() and not args.refresh:
            df = data.load_csv(path)
        else:
            print(f"Downloading {symbol} {args.interval} from Binance since {args.start} ...", file=sys.stderr)
            df = data.fetch_klines(symbol, args.interval, args.start, args.end)
            data.save_csv(df, path)
        note = f"Data: Binance spot {symbol} {args.interval} candles"
    df = df[df.index >= pd.Timestamp(args.start, tz="UTC")]
    if args.end:
        df = df[df.index < pd.Timestamp(args.end, tz="UTC")]
    if len(df) < 300:
        raise SystemExit(f"Only {len(df)} candles for {symbol}; use an earlier --start")
    return df, f"{note}, {df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d} ({len(df):,} bars)."


def config_from(args) -> engine.Config:
    return engine.Config(
        initial_capital=args.capital, risk_per_trade=args.risk / 100, fee_rate=args.fee / 100,
        slippage_bps=args.slippage, max_leverage=args.leverage, allow_short=args.short,
        take_profit_r=args.tp,
    )


def print_stats(stats: dict) -> None:
    width = max(len(v) for v in metrics.LABELS.values())
    for key, label in metrics.LABELS.items():
        if key in stats:
            print(f"  {label:<{width}}  {metrics.fmt(stats[key])}")


# ---------------------------------------------------------------- commands
def cmd_fetch(args) -> None:
    for symbol in args.symbols:
        df = data.fetch_klines(symbol, args.interval, args.start, args.end)
        path = data.cache_path(args.data_dir, symbol, args.interval)
        data.save_csv(df, path)
        print(f"{symbol}: {len(df):,} candles {df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d} -> {path}")


def cmd_backtest(args) -> None:
    candles, note = load_candles(args.symbol, args)
    params = {**strategies.get(args.strategy).defaults, **_parse_params(args.param)}
    sig = strategies.signals(args.strategy, candles, **params)
    res = engine.run(candles, sig, config_from(args), args.strategy, params, args.interval)
    stats = metrics.summarize(res.equity, res.trades, args.interval, candles["close"], res.exposure)
    print(note)
    print(f"{args.symbol} {args.interval} | {args.strategy} {params}")
    print_stats(stats)
    out_dir = Path(args.out) / f"{args.symbol}_{args.interval}_{args.strategy}"
    report.write(res, stats, out_dir, args.symbol, note)
    print(f"\nReport: {out_dir / 'summary.md'}")


def cmd_compare(args) -> None:
    rows = []
    for symbol in args.symbols:
        candles, _ = load_candles(symbol, args)
        bh = metrics.summarize(candles["close"] / candles["close"].iloc[0] * args.capital,
                               pd.DataFrame(columns=engine.TRADE_COLUMNS), args.interval)
        rows.append({"symbol": symbol, "strategy": "buy & hold", "return_%": bh["total_return_pct"],
                     "sharpe": bh["sharpe"], "max_dd_%": bh["max_drawdown_pct"], "trades": 0,
                     "win_%": float("nan"), "expectancy_R": float("nan")})
        for name in args.strategies:
            sig = strategies.signals(name, candles)
            res = engine.run(candles, sig, config_from(args), name, strategies.get(name).defaults, args.interval)
            s = metrics.summarize(res.equity, res.trades, args.interval, exposure=res.exposure)
            rows.append({"symbol": symbol, "strategy": name, "return_%": s["total_return_pct"],
                         "sharpe": s["sharpe"], "max_dd_%": s["max_drawdown_pct"], "trades": s["trades"],
                         "win_%": s["win_rate_pct"], "expectancy_R": s["expectancy_r"]})
    table = pd.DataFrame(rows)
    print(table.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    Path(args.out).mkdir(parents=True, exist_ok=True)
    out = Path(args.out) / f"compare_{args.interval}.csv"
    table.to_csv(out, index=False)
    print(f"\nSaved {out}")


def cmd_optimize(args) -> None:
    candles, note = load_candles(args.symbol, args)
    table = optimize.grid_search(candles, args.strategy, config_from(args), args.interval,
                                 metric=args.metric, min_trades=args.min_trades)
    print(note)
    print(f"Grid search for {args.strategy} on {args.symbol}, ranked by {args.metric}:")
    print(table.head(args.top).to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    print("\nIn-sample results flatter every strategy. Check the winner with `walkforward`.")


def cmd_walkforward(args) -> None:
    candles, note = load_candles(args.symbol, args)
    cfg = config_from(args)
    folds, oos = optimize.walk_forward(candles, args.strategy, cfg, args.interval, folds=args.folds,
                                       metric=args.metric)
    print(note)
    print(folds.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    test_close = candles["close"].loc[oos.index]
    stats = metrics.summarize(oos, pd.DataFrame(columns=engine.TRADE_COLUMNS), args.interval, test_close)
    print("\nStitched out-of-sample result:")
    for key in ("total_return_pct", "cagr_pct", "sharpe", "max_drawdown_pct", "buy_hold_return_pct",
                "buy_hold_max_drawdown_pct"):
        print(f"  {metrics.LABELS[key]:<28} {metrics.fmt(stats[key])}")
    out = Path(args.out) / f"{args.symbol}_{args.interval}_{args.strategy}_walkforward"
    out.mkdir(parents=True, exist_ok=True)
    folds.to_csv(out / "folds.csv", index=False)
    report.plot_equity(oos, test_close, out / "equity.png",
                       f"{args.symbol} {args.strategy}: out-of-sample walk-forward ({args.folds} folds)")
    print(f"\nSaved {out}")


def cmd_size(args) -> None:
    p = journal.position_size(args.equity, args.risk, args.entry, args.stop, args.target)
    side = "LONG" if args.stop < args.entry else "SHORT"
    print(f"{side}  entry {args.entry:,.4f}  stop {args.stop:,.4f} ({p.stop_pct:.2f}% away)")
    print(f"  Risk:      ${p.risk_usd:,.2f} ({args.risk}% of ${args.equity:,.2f})")
    print(f"  Quantity:  {p.qty:,.6f} units")
    print(f"  Notional:  ${p.notional:,.2f}  ({p.leverage_needed:.2f}x of equity)")
    if p.rr is not None:
        print(f"  Reward:risk  {p.rr:.2f}R")
    if p.leverage_needed > 1:
        print("  Note: this size needs leverage. Widen nothing; size down or skip if you trade spot.")


def cmd_journal(args) -> None:
    path = args.file
    if args.action == "add":
        row = journal.add(path, args.symbol, args.side, args.entry, args.stop, args.qty, args.target,
                          args.setup, args.timeframe, args.thesis, args.emotion, args.mode)
        rr = f", planned {row['planned_rr']:.2f}R" if pd.notna(row["planned_rr"]) else ""
        print(f"Logged trade #{row['id']}: {row['side']} {row['symbol']} risking ${row['risk_usd']:,.2f}{rr}")
    elif args.action == "close":
        followed = None if args.followed_plan is None else args.followed_plan == "yes"
        row = journal.close(path, args.id, args.exit, args.fees, followed, args.notes, args.mistakes)
        print(f"Closed trade #{args.id}: P&L ${row['pnl_usd']:,.2f} ({row['r_multiple']:+.2f}R)")
    elif args.action == "list":
        df = journal.load(path)
        cols = ["id", "status", "opened_at", "symbol", "side", "setup", "entry", "stop", "target", "exit",
                "r_multiple"]
        print(df[cols].to_string(index=False) if len(df) else "Journal is empty.")
    elif args.action == "stats":
        s = journal.stats(path)
        print(f"Open trades: {s['open_trades']}   Closed trades: {s['closed_trades']}")
        if s["closed_trades"]:
            print(f"Win rate {s['win_rate_pct']:.1f}% | expectancy {s['expectancy_r']:+.2f}R | "
                  f"profit factor {metrics.fmt(s['profit_factor'])} | total P&L ${s['total_pnl_usd']:,.2f}")
            print(f"Average win {s['avg_win_r']:+.2f}R | average loss {s['avg_loss_r']:+.2f}R")
            for key, title in (("by_setup", "By setup"), ("by_emotion", "By emotion"),
                               ("by_followed_plan", "Followed the plan?")):
                print(f"\n{title}:")
                print(s[key].to_string(float_format=lambda v: f"{v:,.2f}"))


# ---------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="cryptobt", description="Crypto strategy backtester and trade journal")
    sub = p.add_subparsers(dest="command", required=True)

    def data_args(sp, multi=False):
        if multi:
            sp.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
        else:
            sp.add_argument("--symbol", default="BTCUSDT")
        sp.add_argument("--interval", default="4h", choices=list(data.INTERVAL_MINUTES))
        sp.add_argument("--start", default="2021-01-01")
        sp.add_argument("--end", default=None)
        sp.add_argument("--data-dir", default="data")
        sp.add_argument("--refresh", action="store_true", help="re-download instead of using the cache")
        sp.add_argument("--demo", action="store_true", help="use synthetic candles (works offline)")
        sp.add_argument("--out", default="reports")

    def risk_args(sp):
        sp.add_argument("--capital", type=float, default=10_000)
        sp.add_argument("--risk", type=float, default=1.0, help="%% of equity risked per trade")
        sp.add_argument("--fee", type=float, default=0.1, help="%% fee per fill")
        sp.add_argument("--slippage", type=float, default=5, help="slippage in basis points")
        sp.add_argument("--leverage", type=float, default=1.0, help="max notional / equity")
        sp.add_argument("--short", action="store_true", help="allow short trades")
        sp.add_argument("--tp", type=float, default=None, help="take profit at this many R")

    f = sub.add_parser("fetch", help="download candles from Binance into the data cache")
    f.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    f.add_argument("--interval", default="4h", choices=list(data.INTERVAL_MINUTES))
    f.add_argument("--start", default="2021-01-01")
    f.add_argument("--end", default=None)
    f.add_argument("--data-dir", default="data")
    f.set_defaults(func=cmd_fetch)

    b = sub.add_parser("backtest", help="run one strategy and write a report")
    data_args(b)
    risk_args(b)
    b.add_argument("--csv", help="use your own OHLCV CSV instead of Binance")
    b.add_argument("--strategy", default="ema_cross", choices=list(strategies.STRATEGIES))
    b.add_argument("--param", nargs="*", help="override parameters, e.g. fast=10 slow=100")
    b.set_defaults(func=cmd_backtest)

    c = sub.add_parser("compare", help="every strategy on every symbol vs buy & hold")
    data_args(c, multi=True)
    risk_args(c)
    c.add_argument("--strategies", nargs="+", default=list(strategies.STRATEGIES))
    c.set_defaults(func=cmd_compare)

    o = sub.add_parser("optimize", help="grid-search a strategy's parameters (in-sample)")
    data_args(o)
    risk_args(o)
    o.add_argument("--strategy", default="ema_cross", choices=list(strategies.STRATEGIES))
    o.add_argument("--metric", default="sharpe")
    o.add_argument("--min-trades", type=int, default=10)
    o.add_argument("--top", type=int, default=10)
    o.set_defaults(func=cmd_optimize)

    w = sub.add_parser("walkforward", help="optimise on past windows, test on unseen ones")
    data_args(w)
    risk_args(w)
    w.add_argument("--strategy", default="ema_cross", choices=list(strategies.STRATEGIES))
    w.add_argument("--folds", type=int, default=4)
    w.add_argument("--metric", default="sharpe")
    w.set_defaults(func=cmd_walkforward)

    s = sub.add_parser("size", help="position size from account, risk %%, entry and stop")
    s.add_argument("--equity", type=float, required=True)
    s.add_argument("--risk", type=float, default=1.0, help="%% of equity to risk")
    s.add_argument("--entry", type=float, required=True)
    s.add_argument("--stop", type=float, required=True)
    s.add_argument("--target", type=float)
    s.set_defaults(func=cmd_size)

    j = sub.add_parser("journal", help="log paper/live trades and review them")
    j.add_argument("--file", default="journal/journal.csv")
    jsub = j.add_subparsers(dest="action", required=True)
    ja = jsub.add_parser("add")
    ja.add_argument("--symbol", required=True)
    ja.add_argument("--side", required=True, choices=["long", "short"])
    ja.add_argument("--entry", type=float, required=True)
    ja.add_argument("--stop", type=float, required=True)
    ja.add_argument("--qty", type=float, required=True)
    ja.add_argument("--target", type=float)
    ja.add_argument("--setup", default="", help="e.g. 'EMA pullback', 'range breakout'")
    ja.add_argument("--timeframe", default="")
    ja.add_argument("--thesis", default="", help="why you are taking the trade")
    ja.add_argument("--emotion", default="", help="e.g. calm, FOMO, revenge, bored")
    ja.add_argument("--mode", default="paper", choices=["paper", "live"])
    jc = jsub.add_parser("close")
    jc.add_argument("id", type=int)
    jc.add_argument("--exit", type=float, required=True)
    jc.add_argument("--fees", type=float, default=0.0)
    jc.add_argument("--followed-plan", choices=["yes", "no"])
    jc.add_argument("--notes", default="")
    jc.add_argument("--mistakes", default="")
    jsub.add_parser("list")
    jsub.add_parser("stats")
    j.set_defaults(func=cmd_journal)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)
