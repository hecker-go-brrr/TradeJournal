"""Write a backtest's report folder: summary.md, stats.json, trades.csv and equity.png."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import metrics  # noqa: E402
from .engine import BacktestResult  # noqa: E402


def plot_equity(equity: pd.Series, close: pd.Series | None, path: Path, title: str) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    ax1.plot(equity.index, equity.values, color="#2563eb", lw=1.6, label="Strategy")
    if close is not None:
        bh = close / close.iloc[0] * equity.iloc[0]
        ax1.plot(bh.index, bh.values, color="#9ca3af", lw=1.1, label="Buy & hold")
    ax1.set_ylabel("Equity ($)")
    ax1.set_title(title, loc="left", fontsize=12)
    ax1.legend(frameon=False, loc="upper left")
    ax1.grid(alpha=0.25)
    dd = metrics.drawdown_series(equity) * 100
    ax2.fill_between(dd.index, dd.values, 0, color="#dc2626", alpha=0.35, lw=0)
    ax2.set_ylabel("Drawdown (%)")
    ax2.grid(alpha=0.25)
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _stats_table(stats: dict) -> str:
    lines = ["| Metric | Value |", "| --- | --- |"]
    for key, label in metrics.LABELS.items():
        if key in stats:
            lines.append(f"| {label} | {metrics.fmt(stats[key])} |")
    return "\n".join(lines)


def _clean(value):
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def write(result: BacktestResult, stats: dict, out_dir: str | Path, symbol: str, data_note: str) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    title = f"{symbol} {result.interval} | {result.strategy} {result.params}"
    plot_equity(result.equity, result.candles["close"], out / "equity.png", title)
    result.trades.to_csv(out / "trades.csv", index=False)
    (out / "stats.json").write_text(json.dumps(
        {"symbol": symbol, "interval": result.interval, "strategy": result.strategy,
         "params": result.params, "config": result.config.to_dict(),
         "stats": {k: _clean(v) for k, v in stats.items()}}, indent=2))

    cfg = result.config
    recent = result.trades.tail(10)
    trade_lines = ["| Entry | Exit | Side | Entry $ | Exit $ | R | Exit reason |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for _, t in recent.iterrows():
        trade_lines.append(
            f"| {t.entry_time:%Y-%m-%d %H:%M} | {t.exit_time:%Y-%m-%d %H:%M} | {t.side} | "
            f"{t.entry_price:,.2f} | {t.exit_price:,.2f} | {t.r_multiple:+.2f} | {t.exit_reason} |")

    md = f"""# Backtest: {symbol} {result.interval}, {result.strategy}

{data_note}

**Parameters:** `{result.params}`

**Assumptions:** starting capital ${cfg.initial_capital:,.0f}, risk {cfg.risk_per_trade:.1%} of equity per trade,
fees {cfg.fee_rate:.3%} per fill, slippage {cfg.slippage_bps:g} bps, max leverage {cfg.max_leverage:g}x,
shorts {"allowed" if cfg.allow_short else "off"}, take-profit {f"{cfg.take_profit_r:g}R" if cfg.take_profit_r else "none (signal or stop exits)"}.
Signals fill at the next bar's open. Funding payments on perpetual futures are not modelled.

![Equity and drawdown](equity.png)

## Results

{_stats_table(stats)}

## Last {len(recent)} trades

{chr(10).join(trade_lines) if len(recent) else "No trades."}

Full trade list: [trades.csv](trades.csv)
"""
    (out / "summary.md").write_text(md)
    return out
