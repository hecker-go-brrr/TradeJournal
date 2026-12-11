"""Bar-by-bar backtest engine with risk-based position sizing, fees, slippage and stops.

Execution rules (chosen to be conservative and free of look-ahead):
  * Signals are read on a bar's close and filled at the NEXT bar's open.
  * Size = (equity x risk_per_trade) / stop distance, capped by max_leverage.
  * The protective stop is checked every bar against the low (long) or high (short).
    A gap through the stop fills at the open, not at the stop price.
  * If the stop and the target are both touched in one bar, the stop is assumed first.
  * Fees are charged on the notional of every fill; slippage moves market fills against you.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass
class Config:
    initial_capital: float = 10_000.0
    risk_per_trade: float = 0.01      # fraction of equity lost if the stop is hit (before fees)
    fee_rate: float = 0.001           # 0.10% per fill (Binance spot taker); ~0.0004-0.0005 for futures
    slippage_bps: float = 5.0         # adverse slippage on market fills, in basis points
    max_leverage: float = 1.0         # 1.0 = notional never exceeds equity (spot-like)
    allow_short: bool = False         # shorts need a futures/margin account
    take_profit_r: float | None = None  # e.g. 2.0 = take profit at 2R; None = exit on signal/stop only

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class BacktestResult:
    equity: pd.Series
    trades: pd.DataFrame
    candles: pd.DataFrame
    config: Config
    strategy: str
    params: dict
    interval: str
    exposure: float


TRADE_COLUMNS = [
    "entry_time", "exit_time", "side", "entry_price", "exit_price", "qty", "stop", "target",
    "risk_amount", "fees", "pnl", "r_multiple", "return_pct", "bars_held", "exit_reason",
]


def run(candles: pd.DataFrame, sig: pd.DataFrame, config: Config | None = None,
        strategy: str = "custom", params: dict | None = None, interval: str = "4h") -> BacktestResult:
    cfg = config or Config()
    if len(candles) < 2:
        raise ValueError("Need at least two candles to backtest")
    if not candles.index.equals(sig.index):
        raise ValueError("Signals must share the candles' index")

    o = candles["open"].to_numpy(float)
    h = candles["high"].to_numpy(float)
    lo = candles["low"].to_numpy(float)
    c = candles["close"].to_numpy(float)
    times = candles.index
    entry_l = sig["entry_long"].fillna(False).to_numpy(bool)
    exit_l = sig["exit_long"].fillna(False).to_numpy(bool)
    entry_s = sig["entry_short"].fillna(False).to_numpy(bool) & cfg.allow_short
    exit_s = sig["exit_short"].fillna(False).to_numpy(bool)
    stop_dist = sig["stop_dist"].to_numpy(float)
    slip = cfg.slippage_bps / 10_000

    cash = cfg.initial_capital  # realised equity
    pos: dict | None = None
    trades: list[dict] = []
    equity = np.empty(len(c))
    equity[0] = cash
    in_market = 0
    # Bar 0's close can already signal an entry for bar 1's open.
    pending_exit = False
    pending_entry = 1 if entry_l[0] and not entry_s[0] else (-1 if entry_s[0] and not entry_l[0] else 0)

    def close_position(i: int, price: float, reason: str) -> None:
        nonlocal cash, pos
        side, qty = pos["side"], pos["qty"]
        fee = qty * price * cfg.fee_rate
        gross = side * qty * (price - pos["entry_price"])
        cash += gross - fee
        fees = pos["entry_fee"] + fee
        pnl = gross - fees
        trades.append({
            "entry_time": times[pos["i"]], "exit_time": times[i], "side": "long" if side > 0 else "short",
            "entry_price": pos["entry_price"], "exit_price": price, "qty": qty, "stop": pos["stop"],
            "target": pos["target"], "risk_amount": pos["risk"], "fees": fees, "pnl": pnl,
            "r_multiple": pnl / pos["risk"] if pos["risk"] > 0 else np.nan,
            "return_pct": pnl / pos["equity_at_entry"] * 100, "bars_held": i - pos["i"], "exit_reason": reason,
        })
        pos = None

    for i in range(1, len(c)):
        # 1. Exit signalled on the previous close fills at this open.
        if pos is not None and pending_exit:
            close_position(i, o[i] * (1 - pos["side"] * slip), "signal")

        # 2. Entry signalled on the previous close fills at this open.
        if pos is None and pending_entry != 0:
            dist = stop_dist[i - 1]
            if np.isfinite(dist) and dist > 0:
                side = pending_entry
                price = o[i] * (1 + side * slip)
                risk_cash = cash * cfg.risk_per_trade
                qty = min(risk_cash / dist, cfg.max_leverage * cash / price)
                if qty > 0:
                    fee = qty * price * cfg.fee_rate
                    cash -= fee
                    pos = {
                        "side": side, "qty": qty, "entry_price": price, "i": i,
                        "stop": price - side * dist,
                        "target": price + side * cfg.take_profit_r * dist if cfg.take_profit_r else np.nan,
                        "risk": qty * dist, "entry_fee": fee, "equity_at_entry": cash + fee,
                    }

        # 3. Protective stop and take-profit, checked against this bar's range.
        if pos is not None:
            side, stop, target = pos["side"], pos["stop"], pos["target"]
            if side > 0:
                if o[i] <= stop:
                    close_position(i, o[i] * (1 - slip), "stop (gap)")
                elif lo[i] <= stop:
                    close_position(i, stop * (1 - slip), "stop")
                elif np.isfinite(target) and h[i] >= target:
                    close_position(i, max(target, o[i]), "target")
            else:
                if o[i] >= stop:
                    close_position(i, o[i] * (1 + slip), "stop (gap)")
                elif h[i] >= stop:
                    close_position(i, stop * (1 + slip), "stop")
                elif np.isfinite(target) and lo[i] <= target:
                    close_position(i, min(target, o[i]), "target")

        # 4. Mark to market on the close.
        if pos is not None:
            in_market += 1
            equity[i] = cash + pos["side"] * pos["qty"] * (c[i] - pos["entry_price"])
        else:
            equity[i] = cash

        # 5. Read this close's signals; they act at the next open.
        pending_exit = False
        pending_entry = 0
        if pos is not None:
            if pos["side"] > 0:
                pending_exit = exit_l[i] or entry_s[i]
                pending_entry = -1 if entry_s[i] else 0
            else:
                pending_exit = exit_s[i] or entry_l[i]
                pending_entry = 1 if entry_l[i] else 0
        else:
            if entry_l[i] and not entry_s[i]:
                pending_entry = 1
            elif entry_s[i] and not entry_l[i]:
                pending_entry = -1

    if pos is not None:  # close anything still open at the last close
        last = len(c) - 1
        close_position(last, c[last], "end of data")
        equity[last] = cash

    trades_df = pd.DataFrame(trades, columns=TRADE_COLUMNS)
    return BacktestResult(
        equity=pd.Series(equity, index=times, name="equity"),
        trades=trades_df,
        candles=candles,
        config=cfg,
        strategy=strategy,
        params=params or {},
        interval=interval,
        exposure=in_market / (len(c) - 1),
    )
