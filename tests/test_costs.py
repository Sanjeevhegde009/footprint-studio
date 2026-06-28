"""Cost & slippage model unit tests."""
from nifty_gamma.backtest.execution import CostModel
from nifty_gamma.config import load_settings


def _cm() -> CostModel:
    return CostModel.from_settings(load_settings().costs)


def test_slippage_direction():
    cm = _cm()
    ref, rng = 100.0, 4.0
    assert cm.buy_fill(ref, rng) > ref          # buyer pays up
    assert cm.sell_fill(ref, rng) < ref         # seller receives less
    assert cm.sell_fill(0.01, 0.0) >= cm.tick_size  # floored at a tick


def test_round_trip_cost_positive_and_reasonable():
    cm = _cm()
    qty = 75
    entry, exit_ = 100.0, 120.0
    c = cm.round_trip_cost(entry, exit_, qty)
    # cost must be positive and a small-but-material fraction of premium turnover
    assert c > 0
    turnover = (entry + exit_) * qty
    assert 0.001 < c / turnover < 0.05


def test_stt_only_on_sell():
    cm = _cm()
    qty = 75
    # higher exit (sell) price -> higher STT -> higher total cost, all else equal
    c_low = cm.round_trip_cost(100.0, 100.0, qty)
    c_high = cm.round_trip_cost(100.0, 200.0, qty)
    assert c_high > c_low
