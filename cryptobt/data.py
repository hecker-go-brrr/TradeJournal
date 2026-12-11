"""Market data: Binance public klines (no API key), CSV cache, and synthetic demo data."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

BINANCE_SPOT = "https://api.binance.com"
KLINE_LIMIT = 1000  # Binance maximum per request

# Minutes per bar for every interval Binance supports (used for pagination and annualisation).
INTERVAL_MINUTES = {
    "1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30,
    "1h": 60, "2h": 120, "4h": 240, "6h": 360, "8h": 480, "12h": 720,
    "1d": 1440, "3d": 4320, "1w": 10080,
}

OHLCV = ["open", "high", "low", "close", "volume"]


def bars_per_year(interval: str) -> float:
    """Crypto trades 24/7, so a year is 365 full days of bars."""
    return 365 * 24 * 60 / INTERVAL_MINUTES[interval]


def _to_ms(ts: str | pd.Timestamp) -> int:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return int(t.timestamp() * 1000)


def parse_klines(rows: list[list]) -> pd.DataFrame:
    """Turn Binance kline arrays into an OHLCV DataFrame indexed by UTC open time.

    Each row is [open_time, open, high, low, close, volume, close_time, quote_volume,
    trades, taker_buy_base, taker_buy_quote, ignore]; prices arrive as strings.
    """
    if not rows:
        return pd.DataFrame(columns=OHLCV, index=pd.DatetimeIndex([], tz="UTC", name="time"))
    df = pd.DataFrame([r[:6] for r in rows], columns=["time", *OHLCV])
    df["time"] = pd.to_datetime(df["time"].astype("int64"), unit="ms", utc=True)
    df[OHLCV] = df[OHLCV].astype(float)
    return df.set_index("time").sort_index()


def fetch_klines(
    symbol: str,
    interval: str,
    start: str,
    end: str | None = None,
    session=None,
    base_url: str = BINANCE_SPOT,
    pause: float = 0.25,
) -> pd.DataFrame:
    """Download every closed candle between start and end, 1000 at a time."""
    import requests

    if interval not in INTERVAL_MINUTES:
        raise ValueError(f"Unsupported interval {interval!r}")
    http = session or requests.Session()
    start_ms = _to_ms(start)
    end_ms = _to_ms(end) if end else int(time.time() * 1000)
    step_ms = INTERVAL_MINUTES[interval] * 60_000

    frames = []
    cursor = start_ms
    while cursor < end_ms:
        params = {"symbol": symbol.upper(), "interval": interval, "startTime": cursor,
                  "endTime": end_ms, "limit": KLINE_LIMIT}
        for attempt in range(4):
            resp = http.get(f"{base_url}/api/v3/klines", params=params, timeout=15)
            if resp.status_code in (418, 429):  # rate limited: back off
                time.sleep(2 ** attempt * 5)
                continue
            resp.raise_for_status()
            break
        else:
            raise RuntimeError("Binance kept rate-limiting the request; try again later")
        rows = resp.json()
        if not rows:
            break
        frames.append(parse_klines(rows))
        cursor = int(rows[-1][0]) + step_ms
        if len(rows) < KLINE_LIMIT:
            break
        time.sleep(pause)

    if not frames:
        raise RuntimeError(f"No candles returned for {symbol} {interval} from {start}")
    df = pd.concat(frames)
    df = df[~df.index.duplicated(keep="last")]
    # Drop the still-forming candle so backtests only ever see closed bars.
    now = pd.Timestamp.now(tz="UTC")
    df = df[df.index + pd.Timedelta(minutes=INTERVAL_MINUTES[interval]) <= now]
    return df


def cache_path(data_dir: str | Path, symbol: str, interval: str) -> Path:
    return Path(data_dir) / f"{symbol.upper()}_{interval}.csv"


def save_csv(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index_label="time")


def load_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    time_col = "time" if "time" in df.columns else df.columns[0]
    df[time_col] = pd.to_datetime(df[time_col], utc=True)
    df = df.set_index(time_col).sort_index()
    df.index.name = "time"
    df.columns = [c.lower() for c in df.columns]
    missing = [c for c in OHLCV if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    return df[OHLCV].astype(float)


def synthetic_ohlcv(
    n: int = 3000,
    interval: str = "4h",
    start: str = "2022-01-01",
    seed: int = 7,
    start_price: float = 30_000.0,
) -> pd.DataFrame:
    """Random-walk candles with alternating bull, bear and sideways regimes.

    Used for offline demos and tests. It is NOT market data: results on it say
    nothing about real performance.
    """
    rng = np.random.default_rng(seed)
    regimes = rng.choice([0.0006, -0.0005, 0.0], size=n // 250 + 1)
    drift = np.repeat(regimes, 250)[:n]
    vol = 0.012 * (1 + 0.5 * np.abs(np.sin(np.arange(n) / 90)))
    rets = drift + vol * rng.standard_normal(n)
    close = start_price * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[start_price], close[:-1]])
    spread = np.abs(rng.standard_normal(n)) * vol * close * 0.6
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    volume = rng.lognormal(mean=6, sigma=0.4, size=n)
    idx = pd.date_range(start, periods=n, freq=pd.Timedelta(minutes=INTERVAL_MINUTES[interval]), tz="UTC", name="time")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx)
