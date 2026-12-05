"""Event calendar and the two event-aware strategies (late_day_gamma, ibs_reversion)."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from tests.conftest import make_bars
from trader.events import EMPTY, Calendar, Event, EventsError, gap_shock_days, load_calendar
from trader.strategies.ibs_reversion import ibs_targets
from trader.strategies.late_day_gamma import late_day_targets

D = dt.date


def cal(*events: Event) -> Calendar:
    return Calendar(tuple(events))


def test_calendar_filters_by_kind_and_symbol():
    c = cal(
        Event(D(2026, 1, 6), "earnings_amc", frozenset({"SPY", "QQQ"}), "NVDA"),
        Event(D(2026, 1, 7), "fomc", None, "FOMC"),
    )
    assert c.days(frozenset({"earnings_amc"}), "SPY") == {D(2026, 1, 6)}
    assert c.days(frozenset({"earnings_amc"}), "IWM") == frozenset()
    assert c.days(frozenset({"earnings_amc"}), None) == {D(2026, 1, 6)}  # unknown symbol: every event applies
    assert c.days(frozenset({"fomc"}), "IWM") == {D(2026, 1, 7)}


def test_next_session_skips_weekends_and_holidays():
    c = cal(Event(D(2026, 1, 19), "holiday", None, "MLK"))
    assert c.next_session(D(2026, 1, 16)) == D(2026, 1, 20)  # Fri -> Mon holiday -> Tue
    assert c.next_session(D(2026, 1, 6)) == D(2026, 1, 7)


def test_missing_calendar_file_is_an_error(tmp_path):
    with pytest.raises(EventsError, match="build it"):
        load_calendar(tmp_path / "nope.csv")


def test_bad_kind_rejected(tmp_path):
    path = tmp_path / "events.csv"
    path.write_text("date,kind,affects,label\n2026-01-06,rumour,*,x\n")
    with pytest.raises(EventsError, match="unknown kind"):
        load_calendar(path)


def test_repo_calendar_loads_and_has_this_weeks_events():
    c = load_calendar()
    assert D(2026, 11, 17) in c.days(frozenset({"earnings_amc"}), "QQQ")  # NVDA
    assert D(2026, 11, 17) not in c.days(frozenset({"earnings_amc"}), "IWM")
    assert D(2026, 11, 19) in c.days(frozenset({"supply"}), "SPY")  # ANT first trade


def test_gap_shock_flags_only_outsized_gaps():
    bars = make_bars(days=25, seed=3)
    days = sorted(set(bars.index.date))
    shock_day = days[-1]
    shocked = bars.copy()
    on_day = shocked.index.date == shock_day
    shocked.loc[on_day, ["Open", "High", "Low", "Close"]] *= 1.05  # +5% gap at the open
    assert shock_day in gap_shock_days(shocked)
    assert shock_day not in gap_shock_days(bars)


def _up_day_bars() -> pd.DataFrame:
    return make_bars(days=3, seed=1, drift=0.03)  # each day ends well above +0.5% from the prior close


def test_late_day_enters_window_on_up_day_and_is_flat_otherwise():
    bars = _up_day_bars()
    out = late_day_targets(bars, EMPTY)
    times = out.index.time
    window = np.array([dt.time(15, 25) <= t < dt.time(15, 50) for t in times])
    day2 = out.index.date == sorted(set(out.index.date))[1]
    assert (out[window & day2] == 1.0).all()
    assert (out[~window] == 0.0).all()


def test_late_day_skips_event_day():
    bars = _up_day_bars()
    day2 = sorted(set(bars.index.date))[1]
    out = late_day_targets(bars, cal(Event(day2, "fomc", None, "FOMC")))
    assert (out[out.index.date == day2] == 0.0).all()


def test_late_day_earnings_skip_is_symbol_specific():
    bars = _up_day_bars()
    day2 = sorted(set(bars.index.date))[1]
    c = cal(Event(day2, "earnings_amc", frozenset({"QQQ"}), "NVDA"))
    qqq, iwm = bars.copy(), bars.copy()
    qqq.attrs["symbol"], iwm.attrs["symbol"] = "QQQ", "IWM"
    assert late_day_targets(qqq, c)[qqq.index.date == day2].max() == 0.0
    assert late_day_targets(iwm, c)[iwm.index.date == day2].max() == 1.0


def _sell_off_then_recover() -> pd.DataFrame:
    """Day 1 flat, day 2 closes on its low, days 3-4 rally above day 2's high."""
    bars = make_bars(days=4, seed=2)
    days = sorted(set(bars.index.date))
    out = bars.copy()
    for k, day in enumerate(days):
        mask = out.index.date == day
        n = int(mask.sum())
        if k == 1:
            path = 100 - np.linspace(0, 3, n)  # steady decline, close = low
        elif k >= 2:
            path = 97 + np.linspace(0, 5, n) + (k - 2) * 5
        else:
            path = np.full(n, 100.0)
        out.loc[mask, "Open"] = path
        out.loc[mask, "Close"] = path
        out.loc[mask, "High"] = path + 0.01
        out.loc[mask, "Low"] = path - 0.01
    return out


def test_ibs_enters_after_close_on_low_and_exits_above_prior_high():
    bars = _sell_off_then_recover()
    out = ibs_targets(bars, EMPTY)
    days = sorted(set(bars.index.date))
    day2_last = out[out.index.date == days[1]].iloc[-1]
    day3 = out[out.index.date == days[2]]
    assert day2_last == 1.0  # signal on the closing bar, fills at the next open
    assert (day3.iloc[:-1] == 1.0).all()
    assert day3.iloc[-1] == 0.0  # day 3 closed above day 2's high: exit


def test_ibs_entry_blocked_when_next_session_has_cpi():
    bars = _sell_off_then_recover()
    days = sorted(set(bars.index.date))
    out = ibs_targets(bars, cal(Event(days[2], "cpi", None, "CPI")))
    assert out.max() == 0.0


def test_ibs_time_stop_after_ten_sessions():
    bars = make_bars(days=16, seed=4)
    days = sorted(set(bars.index.date))
    out = bars.copy()
    for k, day in enumerate(days):
        mask = out.index.date == day
        n = int(mask.sum())
        path = 100 - k * 0.5 - np.linspace(0, 0.4, n)  # every day closes on its low, never above the prior high
        out.loc[mask, ["Open", "Close"]] = np.column_stack([path, path])
        out.loc[mask, "High"] = path + 0.01
        out.loc[mask, "Low"] = path - 0.01
    targets = ibs_targets(out, EMPTY)
    last_bars = targets.groupby(targets.index.date).tail(1)
    assert list(last_bars.iloc[:11]) == [1.0] * 10 + [0.0]  # entered day 1, exit signal on day 11 (10 sessions held)
