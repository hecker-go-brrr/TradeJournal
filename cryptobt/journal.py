"""Trade journal for paper and live trades, plus a risk-based position-size calculator.

The journal is a plain CSV so it opens in Excel or Google Sheets. Every trade records the
plan (entry, stop, target, size, setup, thesis) before the outcome, so you can later check
whether losses came from bad setups or from not following the plan.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = [
    "id", "status", "opened_at", "closed_at", "symbol", "side", "setup", "timeframe",
    "entry", "stop", "target", "qty", "risk_usd", "planned_rr", "exit", "pnl_usd", "r_multiple",
    "followed_plan", "emotion", "thesis", "notes", "mistakes", "mode",
]


@dataclass
class PositionSize:
    qty: float
    notional: float
    risk_usd: float
    stop_pct: float
    leverage_needed: float
    rr: float | None


def position_size(equity: float, risk_pct: float, entry: float, stop: float,
                  target: float | None = None) -> PositionSize:
    """Units to buy so that hitting the stop loses exactly risk_pct of equity (before fees)."""
    if entry <= 0 or stop <= 0 or entry == stop:
        raise ValueError("Entry and stop must be positive and different")
    if not 0 < risk_pct <= 100:
        raise ValueError("risk_pct is a percentage between 0 and 100")
    risk_usd = equity * risk_pct / 100
    per_unit = abs(entry - stop)
    qty = risk_usd / per_unit
    notional = qty * entry
    rr = None
    if target is not None:
        side = 1 if stop < entry else -1
        rr = side * (target - entry) / per_unit
    return PositionSize(qty, notional, risk_usd, per_unit / entry * 100, notional / equity, rr)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")


def load(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path, dtype={"id": int}, keep_default_na=False, na_values=[""])


def save(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df[COLUMNS].to_csv(path, index=False)


def add(path, symbol: str, side: str, entry: float, stop: float, qty: float,
        target: float | None = None, setup: str = "", timeframe: str = "", thesis: str = "",
        emotion: str = "", mode: str = "paper", opened_at: str | None = None) -> dict:
    side = side.lower()
    if side not in ("long", "short"):
        raise ValueError("side must be long or short")
    if (side == "long" and stop >= entry) or (side == "short" and stop <= entry):
        raise ValueError("The stop must be below entry for a long and above entry for a short")
    df = load(path)
    risk = abs(entry - stop) * qty
    rr = (abs(target - entry) / abs(entry - stop)) if target else np.nan
    row = {c: np.nan for c in COLUMNS}
    row.update({
        "id": int(df["id"].max()) + 1 if len(df) else 1, "status": "open", "opened_at": opened_at or _now(),
        "symbol": symbol.upper(), "side": side, "setup": setup, "timeframe": timeframe, "entry": entry,
        "stop": stop, "target": target if target else np.nan, "qty": qty, "risk_usd": risk, "planned_rr": rr,
        "emotion": emotion, "thesis": thesis, "mode": mode, "notes": "", "mistakes": "", "followed_plan": "",
    })
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True) if len(df) else pd.DataFrame([row], columns=COLUMNS)
    save(df, path)
    return row


def close(path, trade_id: int, exit_price: float, fees: float = 0.0, followed_plan: bool | None = None,
          notes: str = "", mistakes: str = "", closed_at: str | None = None) -> dict:
    df = load(path)
    match = df.index[df["id"] == trade_id]
    if len(match) == 0:
        raise ValueError(f"No trade with id {trade_id}")
    i = match[0]
    if df.at[i, "status"] == "closed":
        raise ValueError(f"Trade {trade_id} is already closed")
    sign = 1 if df.at[i, "side"] == "long" else -1
    pnl = sign * (exit_price - float(df.at[i, "entry"])) * float(df.at[i, "qty"]) - fees
    df["exit"] = df["exit"].astype(float)
    df["pnl_usd"] = df["pnl_usd"].astype(float)
    df["r_multiple"] = df["r_multiple"].astype(float)
    for col in ("closed_at", "notes", "mistakes", "followed_plan", "status"):
        df[col] = df[col].astype(object)
    df.at[i, "status"] = "closed"
    df.at[i, "closed_at"] = closed_at or _now()
    df.at[i, "exit"] = exit_price
    df.at[i, "pnl_usd"] = pnl
    df.at[i, "r_multiple"] = pnl / float(df.at[i, "risk_usd"])
    df.at[i, "notes"] = notes
    df.at[i, "mistakes"] = mistakes
    if followed_plan is not None:
        df.at[i, "followed_plan"] = "yes" if followed_plan else "no"
    save(df, path)
    return df.loc[i].to_dict()


def stats(path) -> dict:
    """Overall numbers plus breakdowns by setup, emotion and plan discipline."""
    df = load(path)
    closed = df[df["status"] == "closed"].copy()
    out = {"open_trades": int((df["status"] == "open").sum()), "closed_trades": len(closed)}
    if closed.empty:
        return out
    closed["r_multiple"] = closed["r_multiple"].astype(float)
    closed["pnl_usd"] = closed["pnl_usd"].astype(float)
    wins = closed["pnl_usd"] > 0
    gross_loss = -closed.loc[~wins, "pnl_usd"].sum()
    out.update({
        "win_rate_pct": wins.mean() * 100,
        "expectancy_r": closed["r_multiple"].mean(),
        "total_pnl_usd": closed["pnl_usd"].sum(),
        "profit_factor": closed.loc[wins, "pnl_usd"].sum() / gross_loss if gross_loss > 0 else float("inf"),
        "avg_win_r": closed.loc[wins, "r_multiple"].mean() if wins.any() else 0.0,
        "avg_loss_r": closed.loc[~wins, "r_multiple"].mean() if (~wins).any() else 0.0,
    })

    def breakdown(col: str) -> pd.DataFrame:
        g = closed.assign(key=closed[col].fillna("").replace("", "(blank)")).groupby("key")
        return pd.DataFrame({"trades": g.size(), "win_rate_pct": g["pnl_usd"].apply(lambda s: (s > 0).mean() * 100),
                             "avg_r": g["r_multiple"].mean(), "pnl_usd": g["pnl_usd"].sum()}).sort_values("avg_r", ascending=False).rename_axis(col)

    out["by_setup"] = breakdown("setup")
    out["by_emotion"] = breakdown("emotion")
    out["by_followed_plan"] = breakdown("followed_plan")
    return out
