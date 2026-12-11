import pytest

from cryptobt import journal


def test_position_size_long_and_short():
    p = journal.position_size(10_000, 1, entry=100, stop=95, target=110)
    assert p.risk_usd == 100 and p.qty == pytest.approx(20) and p.rr == pytest.approx(2)
    s = journal.position_size(10_000, 2, entry=100, stop=104, target=92)
    assert s.qty == pytest.approx(50) and s.rr == pytest.approx(2)


def test_position_size_rejects_bad_input():
    with pytest.raises(ValueError):
        journal.position_size(10_000, 1, entry=100, stop=100)


def test_journal_round_trip(tmp_path):
    f = tmp_path / "j.csv"
    journal.add(f, "btcusdt", "long", entry=100, stop=95, qty=20, target=110, setup="pullback", emotion="calm")
    journal.add(f, "SOLUSDT", "short", entry=200, stop=210, qty=5, setup="breakdown", emotion="FOMO")
    win = journal.close(f, 1, exit_price=110, followed_plan=True)
    loss = journal.close(f, 2, exit_price=210, fees=1, followed_plan=False, mistakes="chased entry")
    assert win["r_multiple"] == pytest.approx(2.0)
    assert loss["r_multiple"] == pytest.approx(-51 / 50)
    s = journal.stats(f)
    assert s["closed_trades"] == 2 and s["win_rate_pct"] == 50
    assert set(s["by_emotion"].index) == {"calm", "FOMO"}
    with pytest.raises(ValueError):
        journal.close(f, 1, exit_price=120)


def test_stop_on_wrong_side_rejected(tmp_path):
    with pytest.raises(ValueError):
        journal.add(tmp_path / "j.csv", "BTCUSDT", "long", entry=100, stop=105, qty=1)
