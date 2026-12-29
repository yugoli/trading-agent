import pandas as pd
import pytest

from trader import strategies  # noqa: F401  (registers built-ins)
from trader.strategy import REGISTRY, StrategyError, StrategySpec, target_positions


ALL = sorted(REGISTRY)
INTRADAY = ["orb", "noise_breakout", "vwap_reversion", "gap_fade", "late_day_gamma", "orb_pair"]


def test_builtins_registered():
    assert {
        "sma_cross", "orb", "noise_breakout", "vwap_reversion", "rsi2_pullback", "rsi2_swing",
        "gap_fade", "late_day_gamma", "ibs_reversion", "overnight_hold", "monday_intraday",
    } <= set(REGISTRY)


@pytest.mark.parametrize("name", ALL)
def test_output_shape_and_range(name, bars):
    spec = REGISTRY[name]
    out = target_positions(spec, bars)
    assert out.index.equals(bars.index)
    assert out.between(-1.0 if spec.signed else 0.0, 1.0).all()


@pytest.mark.parametrize("name", ALL)
def test_no_lookahead(name):
    """Signal at bar t must not change when future bars are removed."""
    from tests.conftest import make_bars

    bars = make_bars(days=40, seed=9, drift=0.01)  # long enough for every lookback to warm up
    spec = REGISTRY[name]
    full = target_positions(spec, bars)
    for cut in (len(bars) // 3, len(bars) // 2, len(bars) - 7):
        partial = target_positions(spec, bars.iloc[:cut])
        pd.testing.assert_series_equal(partial, full.iloc[:cut])


def test_does_not_mutate_input(bars):
    before = bars.copy(deep=True)
    target_positions(REGISTRY["orb"], bars)
    pd.testing.assert_frame_equal(bars, before)


def test_rejects_out_of_range(bars):
    bad = StrategySpec("bad", "test", "5m", lambda b: pd.Series(2.0, index=b.index))
    with pytest.raises(StrategyError, match="range"):
        target_positions(bad, bars)


def test_rejects_wrong_index(bars):
    bad = StrategySpec("bad", "test", "5m", lambda b: pd.Series(0.0, index=b.index[:-1]))
    with pytest.raises(StrategyError, match="index"):
        target_positions(bad, bars)


def test_rejects_nan(bars):
    bad = StrategySpec("bad", "test", "5m", lambda b: pd.Series(float("nan"), index=b.index))
    with pytest.raises(StrategyError, match="NaN"):
        target_positions(bad, bars)


@pytest.mark.parametrize("name", INTRADAY)
def test_intraday_flat_overnight(name):
    from tests.conftest import make_bars

    bars = make_bars(days=40, seed=7)
    out = target_positions(REGISTRY[name], bars)
    last_bar_each_day = out.groupby(out.index.date).tail(1)
    assert (last_bar_each_day == 0.0).all()


def test_orb_enters_on_breakout():
    from tests.conftest import make_bars

    up = make_bars(days=5, drift=0.05, seed=1)
    out = target_positions(REGISTRY["orb"], up)
    assert out.max() == 1.0
    # never in position during the opening range itself
    in_range = out[out.index.time < pd.Timestamp("09:45").time()]
    assert (in_range == 0.0).all()


@pytest.mark.parametrize("name,seed,drift", [("noise_breakout", 2, 0.03), ("vwap_reversion", 5, 0.0), ("rsi2_pullback", 6, 0.0)])
def test_strategy_actually_trades(name, seed, drift):
    from tests.conftest import make_bars

    out = target_positions(REGISTRY[name], make_bars(days=40, seed=seed, drift=drift))
    assert out.max() == 1.0 and out.min() == 0.0


def test_gap_fade_buys_gap_down_and_exits_on_fill():
    from tests.conftest import make_bars

    bars = make_bars(days=2, seed=8)
    day2 = bars.index.normalize() == bars.index.normalize()[-1]
    prior_close = bars.loc[~day2, "Close"].iloc[-1]
    shifted = bars.copy()
    # day 2 opens 1% below the prior close, then rallies through it
    ramp = pd.Series(range(day2.sum()), index=bars.index[day2]) * 0.05
    base = prior_close * 0.99 + ramp
    shifted.loc[day2, "Open"] = base
    shifted.loc[day2, "Close"] = base + 0.04
    shifted.loc[day2, "High"] = base + 0.06
    shifted.loc[day2, "Low"] = base - 0.02
    out = target_positions(REGISTRY["gap_fade"], shifted)[day2]
    assert out.iloc[0] == 1.0
    assert out.iloc[-1] == 0.0
    filled = shifted.loc[day2, "Close"] >= prior_close
    assert (out[filled] == 0.0).all()


def test_rsi2_swing_enters_on_dip_and_enforces_10_session_time_stop():
    # 210 steady uptrend bars -> sharp 3-day dip (RSI2 < 10 while still > SMA200) -> flat below SMA5 for 15 days
    idx = pd.bdate_range("2025-01-02", periods=230, tz="America/New_York")
    closes = [100.0 + i * 0.5 for i in range(210)]  # ends at 204.5, SMA200 ~ 154.75
    # 3 sharp down days -> RSI(2) collapses below 10, price ~190 still well above SMA200
    closes += [200.0, 195.0, 190.0]
    # Stay gently drifting lower/flat below 5-day SMA so exit_sma doesn't trigger before 10 sessions
    closes += [189.5 - 0.1 * k for k in range(17)]
    df = pd.DataFrame(
        {"Open": closes, "High": closes, "Low": closes, "Close": closes, "Volume": 1_000_000},
        index=idx,
    )
    out = target_positions(REGISTRY["rsi2_swing"], df)
    assert out.max() == 1.0
    first_in = int(out.to_numpy().argmax())
    # Must hold at most 10 bars (entry bar through entry+9) and exit on bar entry+10
    assert out.iloc[first_in] == 1.0
    assert out.iloc[first_in + 9] == 1.0
    assert out.iloc[first_in + 10] == 0.0


def test_merge_daily_history_prepends_warmup_without_overlap():
    from trader.live import merge_daily_history

    idx = pd.bdate_range("2025-01-02", periods=220, tz="America/New_York")
    vals = [100.0 + i * 0.2 for i in range(220)]
    hist = pd.DataFrame({"Open": vals[:218], "High": vals[:218], "Low": vals[:218], "Close": vals[:218], "Volume": 1000}, index=idx[:218])
    recent = pd.DataFrame({"Open": vals[-5:], "High": vals[-5:], "Low": vals[-5:], "Close": vals[-5:], "Volume": 2000}, index=idx[-5:])
    merged = merge_daily_history(hist, recent)
    assert len(merged) == 220
    assert merged.index.is_monotonic_increasing and not merged.index.has_duplicates
    # Live-aggregated recent bars take precedence over overlapping history rows
    assert merged.iloc[-5]["Volume"] == 2000


def test_daily_bar_prior_day_guard_and_close_freshness():
    from trader.live import bar_closed_at, is_prior_day_daily_bar

    tz = "America/New_York"
    yesterday = pd.Timestamp("2026-12-15 00:00", tz=tz)
    today = pd.Timestamp("2026-12-16 00:00", tz=tz)
    morning_now = pd.Timestamp("2026-12-16 10:42:01", tz=tz)
    close_now = pd.Timestamp("2026-12-16 15:58:01", tz=tz)

    # Yesterday's daily bar is skipped during today's session; intraday bars are unaffected
    assert is_prior_day_daily_bar("1d", yesterday, morning_now) is True
    assert is_prior_day_daily_bar("1d", today, close_now) is False
    assert is_prior_day_daily_bar("5m", yesterday, morning_now) is False

    # Quiet IEX CEF whose first post-15:54 bar prints at 15:57 (arrives 15:58:01) -> 1s old, not 181s
    closed = bar_closed_at("1d", today, pd.Timestamp("2026-12-16 15:57", tz=tz))
    assert (close_now - closed).total_seconds() == 1.0

    # Genuinely delayed 15:54 bar arriving at 15:58:01 is still 181s old (caught by MAX_BAR_AGE_S)
    delayed = bar_closed_at("1d", today, pd.Timestamp("2026-12-16 15:54", tz=tz))
    assert (close_now - delayed).total_seconds() == 181.0

    # Intraday timeframes keep exact bar_ts + delta
    intraday = pd.Timestamp("2026-12-16 10:30", tz=tz)
    assert bar_closed_at("5m", intraday, pd.Timestamp("2026-12-16 10:34", tz=tz)) == pd.Timestamp("2026-12-16 10:35", tz=tz)


def test_bond_month_end_holds_final_five_trading_days_of_month():
    idx = pd.bdate_range("2026-01-02", "2026-02-10", tz="America/New_York")
    # Exclude MLK Day (2026-01-19) so index matches NYSE sessions
    idx = idx[idx.normalize() != pd.Timestamp("2026-01-19", tz="America/New_York")]
    bars = pd.DataFrame(
        {"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.0, "Volume": 500_000},
        index=idx,
    )
    spec = REGISTRY["bond_month_end"]
    assert spec.limit_order is True and spec.max_spread_bps == 35.0
    out = target_positions(spec, bars)
    # Jan 2026 last trading day is Fri Jan 30 -> signal 1.0 on Jan 23, 26, 27, 28, 29 (5 days) and 0.0 on Jan 30 (exits Feb 2 open)
    jan_ones = [str(ts.date()) for ts, v in out.items() if v == 1.0]
    assert jan_ones == ["2026-01-23", "2026-01-26", "2026-01-27", "2026-01-28", "2026-01-29"]
    assert out.loc[pd.Timestamp("2026-01-30", tz="America/New_York")] == 0.0
