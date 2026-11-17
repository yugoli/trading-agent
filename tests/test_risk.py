import pytest

from trader.risk import OrderIntent, RiskLimits, RiskState, check, plan_order

LIMITS = RiskLimits(max_position_usd=1000, max_daily_loss_usd=50, max_orders_per_day=10, max_bar_age_s=120)
OK_STATE = RiskState(day_pnl_usd=0.0, orders_today=0, position_usd=0.0, kill_switch=False)


def buy(notional=500.0, age=5.0):
    return OrderIntent("SPY", "buy", notional, age)


def sell(notional=500.0, age=5.0):
    return OrderIntent("SPY", "sell", notional, age)


def test_allows_normal_buy():
    assert check(buy(), OK_STATE, LIMITS).allowed


@pytest.mark.parametrize(
    "state,intent,reason",
    [
        (RiskState(0.0, 0, 0.0, True), buy(), "kill switch"),
        (RiskState(-50.0, 0, 0.0, False), buy(), "daily loss"),
        (RiskState(0.0, 10, 0.0, False), buy(), "order count"),
        (RiskState(0.0, 0, 800.0, False), buy(300.0), "position size"),
        (OK_STATE, buy(age=121.0), "stale"),
    ],
)
def test_blocks_buy(state, intent, reason):
    d = check(intent, state, LIMITS)
    assert not d.allowed
    assert reason in d.reason


def test_exit_allowed_under_kill_switch_and_loss_limit():
    state = RiskState(day_pnl_usd=-999.0, orders_today=99, position_usd=500.0, kill_switch=True)
    assert check(sell(), state, LIMITS).allowed


def test_exit_allowed_on_stale_data():
    state = RiskState(0.0, 0, 500.0, False)
    assert check(sell(age=9999.0), state, LIMITS).allowed


def test_rejects_bad_intent():
    assert not check(OrderIntent("SPY", "buy", -1.0, 0.0), OK_STATE, LIMITS).allowed
    assert not check(OrderIntent("SPY", "hold", 10.0, 0.0), OK_STATE, LIMITS).allowed


def test_limits_validate():
    with pytest.raises(ValueError):
        RiskLimits(max_position_usd=0, max_daily_loss_usd=50, max_orders_per_day=10, max_bar_age_s=120)


def test_plan_order_buy_capped():
    intent = plan_order("SPY", target_frac=1.0, position_usd=0.0, equity_usd=5000.0, limits=LIMITS, bar_age_s=1.0)
    assert intent == OrderIntent("SPY", "buy", 1000.0, 1.0)


def test_plan_order_scales_within_position_cap():
    # a 0.47 size on a large account means 47% of the cap, not 47% of equity clipped to the cap
    intent = plan_order("TSLA", target_frac=0.47, position_usd=0.0, equity_usd=100_000.0, limits=LIMITS, bar_age_s=1.0)
    assert intent == OrderIntent("TSLA", "buy", 470.0, 1.0)


def test_plan_order_exit():
    intent = plan_order("SPY", 0.0, position_usd=730.0, equity_usd=5000.0, limits=LIMITS, bar_age_s=1.0)
    assert intent == OrderIntent("SPY", "sell", 730.0, 1.0)


def test_plan_order_noop_when_aligned():
    assert plan_order("SPY", 0.0, 0.0, 5000.0, LIMITS, 1.0) is None
    assert plan_order("SPY", 1.0, 1000.0, 5000.0, LIMITS, 1.0) is None
    # in position and still want in: hold, do not rebalance on drift
    assert plan_order("SPY", 1.0, 950.0, 5000.0, LIMITS, 1.0) is None
