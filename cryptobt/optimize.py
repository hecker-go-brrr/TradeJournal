"""Parameter search and walk-forward testing.

A grid search on the whole history will always find something that looks great. Walk-forward
testing is the honest check: pick parameters on one window, then trade them, untouched, on the
next window you have not looked at, and judge the strategy only on those unseen windows.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from . import engine, metrics, strategies


def _combos(grid: dict) -> list[dict]:
    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]


def _valid(name: str, params: dict) -> bool:
    if name == "ema_cross":
        return params.get("fast", 0) < params.get("slow", 1)
    if name == "donchian_breakout":
        return params.get("exit_window", 0) <= params.get("entry_window", 1)
    return True


def grid_search(candles: pd.DataFrame, name: str, config: engine.Config, interval: str,
                grid: dict | None = None, metric: str = "sharpe", min_trades: int = 5) -> pd.DataFrame:
    """Backtest every parameter combination; rows sorted best first by `metric`."""
    spec = strategies.get(name)
    rows = []
    for combo in _combos(grid or spec.grid):
        params = {**spec.defaults, **combo}
        if not _valid(name, params):
            continue
        sig = strategies.signals(name, candles, **params)
        res = engine.run(candles, sig, config, name, params, interval)
        stats = metrics.summarize(res.equity, res.trades, interval, exposure=res.exposure)
        score = stats.get(metric, np.nan)
        if stats["trades"] < min_trades:
            score = np.nan  # too few trades to trust
        rows.append({**combo, "score": score, "trades": stats["trades"],
                     "total_return_pct": stats["total_return_pct"], "max_drawdown_pct": stats["max_drawdown_pct"],
                     "sharpe": stats["sharpe"], "win_rate_pct": stats["win_rate_pct"]})
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    return table.sort_values("score", ascending=False, na_position="last").reset_index(drop=True)


def walk_forward(candles: pd.DataFrame, name: str, config: engine.Config, interval: str,
                 folds: int = 4, train_frac: float = 0.6, metric: str = "sharpe",
                 warmup: int = 250, min_trades: int = 3) -> tuple[pd.DataFrame, pd.Series]:
    """Rolling windows: optimise on each training slice, then trade the following test slice.

    Returns a per-fold table and the stitched out-of-sample equity curve.
    Test slices include `warmup` earlier bars so indicators are ready, but only bars inside the
    test slice are traded and counted.
    """
    n = len(candles)
    window = n // (folds * (1 - train_frac) + train_frac)  # each fold = train + test, tests tile the end
    test_len = int(window * (1 - train_frac))
    train_len = int(window * train_frac)
    if test_len < 20 or train_len < warmup:
        raise ValueError("Not enough data for this many folds; fetch more history or use fewer folds")

    spec = strategies.get(name)
    rows, curves = [], []
    capital = config.initial_capital
    for k in range(folds):
        test_end = n - (folds - 1 - k) * test_len
        test_start = test_end - test_len
        train_start = max(0, test_start - train_len)
        train = candles.iloc[train_start:test_start]

        table = grid_search(train, name, config, interval, metric=metric, min_trades=min_trades)
        best = table.dropna(subset=["score"])
        chosen = {**spec.defaults, **({k2: best.iloc[0][k2] for k2 in spec.grid} if len(best) else {})}
        chosen = {k2: (int(v) if float(v).is_integer() else float(v)) for k2, v in chosen.items()}

        # Indicators see the warm-up bars; trading is only allowed inside the test slice.
        ctx = candles.iloc[max(0, test_start - warmup):test_end]
        sig = strategies.signals(name, ctx, **chosen)
        before_test = sig.index < candles.index[test_start]
        sig.loc[before_test, ["entry_long", "entry_short"]] = False
        cfg = engine.Config(**{**config.to_dict(), "initial_capital": capital})
        res = engine.run(ctx, sig, cfg, name, chosen, interval)
        eq = res.equity[~before_test]
        trades = res.trades[res.trades["entry_time"] >= candles.index[test_start]]
        stats = metrics.summarize(eq, trades, interval)
        rows.append({
            "fold": k + 1,
            "train": f"{train.index[0]:%Y-%m-%d} to {train.index[-1]:%Y-%m-%d}",
            "test": f"{eq.index[0]:%Y-%m-%d} to {eq.index[-1]:%Y-%m-%d}",
            "params": chosen,
            "in_sample_score": float(best.iloc[0]["score"]) if len(best) else np.nan,
            "oos_return_pct": stats["total_return_pct"],
            "oos_sharpe": stats["sharpe"],
            "oos_max_dd_pct": stats["max_drawdown_pct"],
            "oos_trades": stats["trades"],
        })
        curves.append(eq)
        capital = float(eq.iloc[-1])

    return pd.DataFrame(rows), pd.concat(curves)
