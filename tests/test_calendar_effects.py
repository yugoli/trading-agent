"""Overnight hold (close -> open) and Monday-only intraday (open -> close)."""

import pandas as pd
import pytest

from tests.conftest import make_bars
from trader import strategies  # noqa: F401
from trader.backtest import run_backtest
from trader.strategies._calendar import is_trading_day, next_trading_day
from trader.strategy import REGISTRY, target_positions


def _session(day: str) -> pd.DataFrame:
    idx = pd.date_range(f"{day} 09:30", f"{day} 15:55", freq="5min", tz="America/New_York")
    return pd.DataFrame({"Open": 100.0, "High": 100.1, "Low": 99.9, "Close": 100.0, "Volume": 1000.0}, index=idx)


def _sessions(*days: str) -> pd.DataFrame:
    return pd.concat([_session(d) for d in days])


def _held_on(out: pd.Series, day: str) -> pd.Series:
    return out[out.index.strftime("%Y-%m-%d") == day]


# --- market calendar -----------------------------------------------------------


@pytest.mark.parametrize(
    "day,open_",
    [
        ("2026-01-19", False),  # MLK Day
        ("2026-04-03", False),  # Good Friday
        ("2026-11-26", False),  # Thanksgiving
        ("2026-12-25", False),  # Christmas
        ("2026-07-03", False),  # Independence Day observed (Jul 4 is a Saturday)
        ("2026-10-12", True),  # Columbus Day: federal holiday, market open
        ("2026-11-11", True),  # Veterans Day: federal holiday, market open
        ("2026-11-21", False),  # Saturday
        ("2026-11-23", True),
    ],
)
def test_is_trading_day(day, open_):
    assert is_trading_day(pd.Timestamp(day)) is open_


def test_next_trading_day_skips_weekends_and_holidays():
    assert next_trading_day(pd.Timestamp("2026-11-20")) == pd.Timestamp("2026-11-23")  # Fri -> Mon
    assert next_trading_day(pd.Timestamp("2026-01-16")) == pd.Timestamp("2026-01-20")  # Fri -> Tue (MLK)
    assert next_trading_day(pd.Timestamp("2026-04-02")) == pd.Timestamp("2026-04-06")  # Thu -> Mon (Good Friday)


# --- overnight hold ------------------------------------------------------------


def test_overnight_signals_only_on_the_bar_before_the_close_bar():
    out = target_positions(REGISTRY["overnight_hold"], _sessions("2026-11-16", "2026-11-17"))
    on = out[out == 1.0]
    assert sorted({ts.strftime("%H:%M") for ts in on.index}) == ["15:50"]
    assert len(on) == 2


def test_overnight_backtest_holds_close_to_next_open():
    bars = make_bars(days=6, seed=31)
    r = run_backtest(REGISTRY["overnight_hold"], bars, cost_bps=0)
    assert r.trades == 6  # one per night; the last one is closed at the end of the data
    trades_held_overnight = r.exposure_pct < 10
    assert trades_held_overnight


def test_overnight_skips_half_days():
    # a half day ends at 13:00: there is no 15:50 bar, so no overnight position
    half = _session("2026-11-27").between_time("09:30", "12:55")
    out = target_positions(REGISTRY["overnight_hold"], half)
    assert (out == 0.0).all()


# --- Monday intraday -----------------------------------------------------------


def test_monday_buys_at_monday_open_and_exits_before_close():
    out = target_positions(REGISTRY["monday_intraday"], _sessions("2026-11-19", "2026-11-20", "2026-11-23", "2026-11-24"))
    friday, monday = _held_on(out, "2026-11-20"), _held_on(out, "2026-11-23")
    # decision on Friday's last bar fills at Monday's open
    assert friday.iloc[-1] == 1.0 and (friday.iloc[:-1] == 0.0).all()
    # hold Monday, signal flat on the 15:50 bar so the sale fills at 15:55
    assert (monday[monday.index.strftime("%H:%M") < "15:50"] == 1.0).all()
    assert (monday[monday.index.strftime("%H:%M") >= "15:50"] == 0.0).all()
    assert (_held_on(out, "2026-11-19") == 0.0).all() and (_held_on(out, "2026-11-24") == 0.0).all()


def test_monday_skipped_when_monday_is_a_holiday():
    out = target_positions(REGISTRY["monday_intraday"], _sessions("2026-01-16", "2026-01-20"))  # MLK in between
    assert (out == 0.0).all()


def test_monday_after_good_friday_bought_from_thursday():
    out = target_positions(REGISTRY["monday_intraday"], _sessions("2026-04-02", "2026-04-06"))
    assert _held_on(out, "2026-04-02").iloc[-1] == 1.0
    assert _held_on(out, "2026-04-06").iloc[0] == 1.0


def test_monday_backtest_trades_once_per_week():
    bars = make_bars(days=20, seed=32)  # weekdays 2026-01-05 .. 2026-01-30
    bars = bars[bars.index.strftime("%Y-%m-%d") != "2026-01-19"]  # the market is shut on MLK Day
    r = run_backtest(REGISTRY["monday_intraday"], bars, cost_bps=0)
    # Jan 5 (no prior session, so it enters at 9:35), Jan 12 and Jan 26; no trade in the MLK week
    assert r.trades == 3
