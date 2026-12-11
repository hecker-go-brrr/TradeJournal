"""Performance and risk statistics for an equity curve and its trades."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import INTERVAL_MINUTES, bars_per_year


def max_drawdown(equity: pd.Series) -> tuple[float, pd.Timedelta]:
    """Deepest peak-to-trough fall (negative fraction) and the longest peak-to-recovery time."""
    peak = equity.cummax()
    dd = equity / peak - 1
    times = equity.index
    longest = pd.Timedelta(0)
    peak_time = None  # time of the high that the current drawdown started from
    for i, flag in enumerate((dd < 0).to_numpy()):
        if flag and peak_time is None:
            peak_time = times[i - 1] if i > 0 else times[0]
        elif not flag and peak_time is not None:
            longest = max(longest, times[i] - peak_time)
            peak_time = None
    if peak_time is not None:
        longest = max(longest, times[-1] - peak_time)
    return float(dd.min()), longest


def drawdown_series(equity: pd.Series) -> pd.Series:
    return equity / equity.cummax() - 1


def summarize(equity: pd.Series, trades: pd.DataFrame, interval: str,
              benchmark_close: pd.Series | None = None, exposure: float | None = None) -> dict:
    """Headline statistics. Annualised figures assume 24/7 trading (365 days a year)."""
    n_years = len(equity) * INTERVAL_MINUTES[interval] / (365 * 24 * 60)
    rets = equity.pct_change().dropna()
    ppy = bars_per_year(interval)
    total = equity.iloc[-1] / equity.iloc[0] - 1
    cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1 / n_years) - 1 if n_years > 0 and equity.iloc[-1] > 0 else np.nan
    vol = rets.std() * np.sqrt(ppy)
    sharpe = rets.mean() / rets.std() * np.sqrt(ppy) if rets.std() > 0 else np.nan
    downside = rets[rets < 0].std()
    sortino = rets.mean() / downside * np.sqrt(ppy) if downside and downside > 0 else np.nan
    mdd, mdd_time = max_drawdown(equity)

    stats = {
        "start": equity.index[0].strftime("%Y-%m-%d"),
        "end": equity.index[-1].strftime("%Y-%m-%d"),
        "final_equity": float(equity.iloc[-1]),
        "total_return_pct": total * 100,
        "cagr_pct": cagr * 100,
        "ann_volatility_pct": vol * 100,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown_pct": mdd * 100,
        "longest_drawdown_days": mdd_time.total_seconds() / 86400,
        "calmar": (cagr / abs(mdd)) if mdd < 0 and np.isfinite(cagr) else np.nan,
        "exposure_pct": exposure * 100 if exposure is not None else np.nan,
    }
    stats.update(trade_stats(trades))
    if benchmark_close is not None and len(benchmark_close) > 1:
        bh = benchmark_close / benchmark_close.iloc[0]
        stats["buy_hold_return_pct"] = (bh.iloc[-1] - 1) * 100
        stats["buy_hold_max_drawdown_pct"] = max_drawdown(bh)[0] * 100
    return stats


def trade_stats(trades: pd.DataFrame) -> dict:
    n = len(trades)
    if n == 0:
        return {"trades": 0, "win_rate_pct": np.nan, "profit_factor": np.nan, "avg_win": np.nan,
                "avg_loss": np.nan, "expectancy_r": np.nan, "avg_bars_held": np.nan,
                "best_trade_r": np.nan, "worst_trade_r": np.nan, "max_consecutive_losses": 0,
                "total_fees": 0.0}
    wins = trades[trades["pnl"] > 0]
    losses = trades[trades["pnl"] <= 0]
    gross_loss = -losses["pnl"].sum()
    streak = longest = 0
    for pnl in trades["pnl"]:
        streak = streak + 1 if pnl <= 0 else 0
        longest = max(longest, streak)
    return {
        "trades": n,
        "win_rate_pct": len(wins) / n * 100,
        "profit_factor": wins["pnl"].sum() / gross_loss if gross_loss > 0 else np.inf,
        "avg_win": wins["pnl"].mean() if len(wins) else 0.0,
        "avg_loss": losses["pnl"].mean() if len(losses) else 0.0,
        "expectancy_r": trades["r_multiple"].mean(),
        "avg_bars_held": trades["bars_held"].mean(),
        "best_trade_r": trades["r_multiple"].max(),
        "worst_trade_r": trades["r_multiple"].min(),
        "max_consecutive_losses": longest,
        "total_fees": trades["fees"].sum(),
    }


LABELS = {
    "start": "Start", "end": "End", "final_equity": "Final equity ($)",
    "total_return_pct": "Total return (%)", "cagr_pct": "CAGR (%)",
    "ann_volatility_pct": "Annualised volatility (%)", "sharpe": "Sharpe ratio",
    "sortino": "Sortino ratio", "max_drawdown_pct": "Max drawdown (%)",
    "longest_drawdown_days": "Longest drawdown (days)", "calmar": "Calmar ratio",
    "exposure_pct": "Time in market (%)", "trades": "Trades", "win_rate_pct": "Win rate (%)",
    "profit_factor": "Profit factor", "avg_win": "Average win ($)", "avg_loss": "Average loss ($)",
    "expectancy_r": "Expectancy (R per trade)", "avg_bars_held": "Average bars held",
    "best_trade_r": "Best trade (R)", "worst_trade_r": "Worst trade (R)",
    "max_consecutive_losses": "Max consecutive losses", "total_fees": "Total fees ($)",
    "buy_hold_return_pct": "Buy & hold return (%)", "buy_hold_max_drawdown_pct": "Buy & hold max drawdown (%)",
}


def fmt(value) -> str:
    if isinstance(value, str):
        return value
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    if isinstance(value, float) and np.isinf(value):
        return "inf"
    if isinstance(value, (int, np.integer)):
        return f"{value:,}"
    return f"{value:,.2f}"
