"""Strategies turn candles into signals. The engine decides how and when to trade them.

Every strategy returns a DataFrame aligned to the candles with:
    entry_long, exit_long, entry_short, exit_short  (bool, evaluated on the bar's CLOSE)
    stop_dist                                        (price distance to the protective stop)

Signals on bar t are filled at the OPEN of bar t+1 by the engine, so no strategy can
trade on information it would not have had yet.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from . import indicators as ind


def _frame(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in ("entry_long", "exit_long", "entry_short", "exit_short"):
        out[col] = False
    return out


def ema_cross(df: pd.DataFrame, fast: int = 20, slow: int = 50, atr_period: int = 14,
              atr_mult: float = 2.5) -> pd.DataFrame:
    """Trend following: go with the market when the fast EMA crosses the slow EMA."""
    if fast >= slow:
        raise ValueError("fast must be shorter than slow")
    f, s = ind.ema(df["close"], fast), ind.ema(df["close"], slow)
    above = f > s
    cross_up = above & ~above.shift(1, fill_value=False) & s.notna()
    cross_down = ~above & above.shift(1, fill_value=False) & s.notna()
    out = _frame(df)
    out["entry_long"], out["exit_long"] = cross_up, cross_down
    out["entry_short"], out["exit_short"] = cross_down, cross_up
    out["stop_dist"] = ind.atr(df, atr_period) * atr_mult
    return out


def rsi_reversion(df: pd.DataFrame, period: int = 14, oversold: float = 30, overbought: float = 70,
                  exit_level: float = 50, trend_sma: int = 200, atr_period: int = 14,
                  atr_mult: float = 2.0) -> pd.DataFrame:
    """Mean reversion: buy oversold dips in an uptrend, sell overbought rips in a downtrend."""
    r = ind.rsi(df["close"], period)
    trend = ind.sma(df["close"], trend_sma)
    up, down = df["close"] > trend, df["close"] < trend
    out = _frame(df)
    out["entry_long"] = (r < oversold) & up
    out["exit_long"] = r > exit_level
    out["entry_short"] = (r > overbought) & down
    out["exit_short"] = r < exit_level
    out["stop_dist"] = ind.atr(df, atr_period) * atr_mult
    return out


def donchian_breakout(df: pd.DataFrame, entry_window: int = 55, exit_window: int = 20,
                      atr_period: int = 20, atr_mult: float = 2.0) -> pd.DataFrame:
    """Turtle-style breakout: buy a close above the N-bar high, exit below the M-bar low."""
    upper, lower = ind.donchian(df, entry_window)
    exit_upper, exit_lower = ind.donchian(df, exit_window)
    out = _frame(df)
    out["entry_long"] = df["close"] > upper
    out["exit_long"] = df["close"] < exit_lower
    out["entry_short"] = df["close"] < lower
    out["exit_short"] = df["close"] > exit_upper
    out["stop_dist"] = ind.atr(df, atr_period) * atr_mult
    return out


@dataclass(frozen=True)
class StrategySpec:
    func: Callable[..., pd.DataFrame]
    description: str
    defaults: dict
    grid: dict = field(default_factory=dict)  # parameter ranges for optimisation


STRATEGIES: dict[str, StrategySpec] = {
    "ema_cross": StrategySpec(
        ema_cross, "Trend following on a fast/slow EMA crossover with an ATR stop",
        {"fast": 20, "slow": 50, "atr_mult": 2.5},
        {"fast": [10, 20, 30], "slow": [50, 100, 150], "atr_mult": [2.0, 3.0]},
    ),
    "rsi_reversion": StrategySpec(
        rsi_reversion, "Buy RSI dips above the 200 SMA, short RSI spikes below it",
        {"period": 14, "oversold": 30, "overbought": 70, "exit_level": 50, "atr_mult": 2.0},
        {"oversold": [25, 30, 35], "overbought": [65, 70, 75], "atr_mult": [1.5, 2.5]},
    ),
    "donchian_breakout": StrategySpec(
        donchian_breakout, "Turtle-style channel breakout with an ATR stop",
        {"entry_window": 55, "exit_window": 20, "atr_mult": 2.0},
        {"entry_window": [20, 40, 55], "exit_window": [10, 20], "atr_mult": [2.0, 3.0]},
    ),
}


def get(name: str) -> StrategySpec:
    try:
        return STRATEGIES[name]
    except KeyError:
        raise ValueError(f"Unknown strategy {name!r}; choose from {', '.join(STRATEGIES)}") from None


def signals(name: str, df: pd.DataFrame, **params) -> pd.DataFrame:
    spec = get(name)
    return spec.func(df, **{**spec.defaults, **params})
