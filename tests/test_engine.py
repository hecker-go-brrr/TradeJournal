import numpy as np
import pandas as pd
import pytest

from cryptobt import data, engine, indicators, metrics, optimize, strategies


def candles(prices_open, prices_close, highs=None, lows=None):
    n = len(prices_open)
    idx = pd.date_range("2024-01-01", periods=n, freq="4h", tz="UTC")
    o, c = np.asarray(prices_open, float), np.asarray(prices_close, float)
    h = np.asarray(highs, float) if highs is not None else np.maximum(o, c)
    lo = np.asarray(lows, float) if lows is not None else np.minimum(o, c)
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": 1.0}, index=idx)


def signals_for(df, entry_at=None, exit_at=None, stop_dist=10.0, short=False):
    sig = pd.DataFrame(False, index=df.index, columns=["entry_long", "exit_long", "entry_short", "exit_short"])
    sig["stop_dist"] = stop_dist
    if entry_at is not None:
        sig.iloc[entry_at, sig.columns.get_loc("entry_short" if short else "entry_long")] = True
    if exit_at is not None:
        sig.iloc[exit_at, sig.columns.get_loc("exit_short" if short else "exit_long")] = True
    return sig


NO_COSTS = dict(fee_rate=0.0, slippage_bps=0.0)


def test_signal_fills_at_next_open_not_same_close():
    df = candles([100, 105, 110, 120], [101, 106, 111, 121])
    res = engine.run(df, signals_for(df, entry_at=0, exit_at=2), engine.Config(**NO_COSTS))
    t = res.trades.iloc[0]
    assert t.entry_price == 105  # bar 1 open, not bar 0 close
    assert t.exit_price == 120   # exit signal on bar 2 close fills at bar 3 open
    assert t.exit_reason == "signal"


def test_position_size_risks_exactly_one_percent():
    df = candles([100] * 4, [100] * 4)
    res = engine.run(df, signals_for(df, entry_at=0, stop_dist=5.0), engine.Config(**NO_COSTS))
    t = res.trades.iloc[0]
    # 1% of 10,000 = 100 at risk; 5 per unit -> 20 units, notional 2,000 (under 1x cap)
    assert t.qty == pytest.approx(20)
    assert t.risk_amount == pytest.approx(100)


def test_leverage_cap_limits_size():
    df = candles([100] * 4, [100] * 4)
    res = engine.run(df, signals_for(df, entry_at=0, stop_dist=0.1), engine.Config(**NO_COSTS))
    assert res.trades.iloc[0].qty * 100 == pytest.approx(10_000)  # capped at 1x equity


def test_stop_hit_loses_one_r():
    df = candles([100, 100, 99], [100, 99, 95], lows=[100, 99, 94])
    res = engine.run(df, signals_for(df, entry_at=0, stop_dist=5.0), engine.Config(**NO_COSTS))
    t = res.trades.iloc[0]
    assert t.exit_reason == "stop" and t.exit_price == 95
    assert t.r_multiple == pytest.approx(-1.0)
    assert res.equity.iloc[-1] == pytest.approx(9_900)


def test_gap_through_stop_fills_at_open():
    df = candles([100, 100, 90], [100, 99, 91], lows=[100, 99, 89])
    res = engine.run(df, signals_for(df, entry_at=0, stop_dist=5.0), engine.Config(**NO_COSTS))
    t = res.trades.iloc[0]
    assert t.exit_reason == "stop (gap)" and t.exit_price == 90
    assert t.r_multiple == pytest.approx(-2.0)


def test_stop_assumed_before_target_in_same_bar():
    df = candles([100, 100, 100], [100, 100, 100], highs=[100, 100, 120], lows=[100, 100, 90])
    cfg = engine.Config(take_profit_r=2.0, **NO_COSTS)
    res = engine.run(df, signals_for(df, entry_at=0, stop_dist=5.0), cfg)
    assert res.trades.iloc[0].exit_reason == "stop"


def test_take_profit():
    df = candles([100, 100, 104], [100, 101, 108], highs=[100, 101, 111])
    cfg = engine.Config(take_profit_r=2.0, **NO_COSTS)
    res = engine.run(df, signals_for(df, entry_at=0, stop_dist=5.0), cfg)
    t = res.trades.iloc[0]
    assert t.exit_reason == "target" and t.exit_price == 110
    assert t.r_multiple == pytest.approx(2.0)


def test_short_profits_when_price_falls():
    df = candles([100, 100, 90, 80], [100, 95, 85, 80])
    cfg = engine.Config(allow_short=True, **NO_COSTS)
    res = engine.run(df, signals_for(df, entry_at=0, exit_at=2, stop_dist=10.0, short=True), cfg)
    t = res.trades.iloc[0]
    assert t.side == "short" and t.pnl == pytest.approx(10 * 20)  # 10 units x 20 points


def test_shorts_ignored_unless_allowed():
    df = candles([100] * 4, [100] * 4)
    res = engine.run(df, signals_for(df, entry_at=0, short=True), engine.Config(**NO_COSTS))
    assert res.trades.empty


def test_fees_and_slippage_reduce_pnl():
    df = candles([100, 100, 100], [100, 100, 100])
    res = engine.run(df, signals_for(df, entry_at=0, stop_dist=50), engine.Config(fee_rate=0.001, slippage_bps=10))
    t = res.trades.iloc[0]
    assert t.pnl < 0 and t.fees > 0


def test_no_lookahead_signals_unchanged_by_future_bars():
    df = data.synthetic_ohlcv(n=800)
    for name in strategies.STRATEGIES:
        full = strategies.signals(name, df)
        cut = strategies.signals(name, df.iloc[:600])
        pd.testing.assert_frame_equal(full.iloc[:600], cut, check_freq=False)


def test_rsi_bounds_and_atr_positive():
    df = data.synthetic_ohlcv(n=500)
    r = indicators.rsi(df["close"]).dropna()
    assert r.between(0, 100).all()
    assert (indicators.atr(df).dropna() > 0).all()


def test_max_drawdown():
    idx = pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC")
    eq = pd.Series([100, 120, 90, 95, 130], index=idx)
    dd, duration = metrics.max_drawdown(eq)
    assert dd == pytest.approx(-0.25)
    assert duration == pd.Timedelta(days=3)


def test_equity_matches_trade_pnl():
    df = data.synthetic_ohlcv(n=1500)
    res = engine.run(df, strategies.signals("ema_cross", df), engine.Config(allow_short=True))
    assert res.equity.iloc[-1] == pytest.approx(10_000 + res.trades["pnl"].sum())


def test_walk_forward_runs_and_tiles_test_windows():
    df = data.synthetic_ohlcv(n=3000)
    folds, oos = optimize.walk_forward(df, "ema_cross", engine.Config(), "4h", folds=3)
    assert len(folds) == 3
    assert oos.index.is_monotonic_increasing
    assert oos.index[-1] == df.index[-1]


def test_parse_klines():
    rows = [[1704067200000, "42000.1", "42500", "41800", "42300.5", "12.5", 1704081599999, "0", 10, "0", "0", "0"]]
    df = data.parse_klines(rows)
    assert df.index[0] == pd.Timestamp("2024-01-01", tz="UTC")
    assert df.iloc[0].close == pytest.approx(42300.5)


def test_fetch_paginates(monkeypatch):
    step = 4 * 3600 * 1000
    start = 1704067200000

    class Resp:
        def __init__(self, rows):
            self.rows, self.status_code = rows, 200

        def raise_for_status(self):
            pass

        def json(self):
            return self.rows

    class Session:
        calls = []

        def get(self, url, params, timeout):
            self.calls.append(params["startTime"])
            first = (params["startTime"] - start) // step
            count = 1000 if first == 0 else 200
            rows = [[start + (first + i) * step, "1", "2", "0.5", "1.5", "10", 0, 0, 0, 0, 0, 0] for i in range(count)]
            return Resp(rows)

    monkeypatch.setattr(data.time, "sleep", lambda s: None)
    df = data.fetch_klines("BTCUSDT", "4h", "2024-01-01", "2025-01-01", session=Session())
    assert len(Session.calls) == 2
    assert len(df) == 1200 and df.index.is_unique
