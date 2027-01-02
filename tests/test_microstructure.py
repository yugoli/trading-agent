import json

import numpy as np
import pandas as pd
import pytest

from trader import strategies  # noqa: F401
from trader.journal import Journal
from trader.microstructure import MICRO_RULES_PATH, compute_gauges, entry_limit, load_micro_rules, spread_cap

RULES = load_micro_rules()


def minutes(days=25, seed=2, until="10:05"):
    rng = np.random.default_rng(seed)
    frames = []
    for day in pd.bdate_range("2026-03-02", periods=days, tz="America/New_York"):
        idx = pd.date_range(day + pd.Timedelta("9h30min"), day + pd.Timedelta("15h59min"), freq="1min")
        close = 100 * np.exp(np.cumsum(rng.normal(0, 3e-4, len(idx))))
        frames.append(pd.DataFrame(
            {"Open": np.r_[100.0, close[:-1]], "High": close + 0.05, "Low": close - 0.05, "Close": close,
             "Volume": rng.integers(900, 1100, len(idx)).astype(float)}, index=idx))
    out = pd.concat(frames)
    end = out.index[-1].normalize() + pd.Timedelta(f"{until}:00")
    return out[out.index < end], end


def read(frame, end, spread=5.0, **kw):
    return compute_gauges(frame, end, spread, 15.0, RULES, **kw)


def test_shipped_mode_is_observe_so_orders_do_not_change():
    assert RULES["mode"] == "observe"


def test_bad_mode_is_rejected(tmp_path):
    path = tmp_path / "m.json"
    path.write_text(json.dumps({**json.loads(MICRO_RULES_PATH.read_text()), "mode": "on"}))
    with pytest.raises(ValueError, match="mode"):
        load_micro_rules(path)


def test_spread_cap_by_kind_and_strategy():
    assert spread_cap("TSLA", RULES, is_fund=False) == 15
    assert spread_cap("SPY", RULES, is_fund=True) == 15
    assert spread_cap("PDI", RULES, is_fund=True) == 50
    assert spread_cap("PDI", RULES, is_fund=True, strategy_cap=35) == 35


def test_wide_spread_missing_quote_and_gap_skip():
    frame, end = minutes()
    assert "spread_cap" in read(frame, end, spread=16).flags and read(frame, end, spread=16).action == "skip"
    assert read(frame, end, spread=None).action == "skip"
    gap = (end - pd.Timedelta("3min"), end - pd.Timedelta("2min"))
    assert "feed_gap" in read(frame, end, gaps=[gap]).flags
    old = (end - pd.Timedelta("30min"), end - pd.Timedelta("20min"))
    assert "feed_gap" not in read(frame, end, gaps=[old]).flags


def test_stressed_bar_shrinks_then_skips():
    frame, end = minutes()
    last = frame.index[-5:]
    calm = read(frame, end)
    assert calm.size_mult <= 1.0 and not {"amihud", "high_rv"} & set(calm.flags)

    wild = frame.copy()
    wild.loc[last, "Close"] = [100.0, 104.0, 100.0, 104.0, 100.0]
    got = read(wild, end)
    assert "high_rv" in got.flags and got.action == "skip"


def test_haircut_formula_between_full_and_half():
    frame, end = minutes()
    thin = frame.copy()
    base = frame[frame.index.time == frame.index[-1].time()]["Volume"]
    same = frame.groupby(frame.index.floor("5min"))["Volume"].sum()
    bucket = same[(same.index.time == frame.index[-5].time())].iloc[:-1].iloc[-20:]
    thin.loc[frame.index[-5:], "Volume"] = (bucket.mean() - 1.5 * bucket.std(ddof=1)) / 5
    got = read(thin, end)
    assert len(base) and got.volume_z == pytest.approx(-1.5)
    assert got.stress == pytest.approx(0.5, abs=1e-3) and got.size_mult == pytest.approx(1 / 1.5, abs=1e-3)
    assert got.action == "reduce"


def test_amihud_flag_skips():
    frame, end = minutes()
    illiquid = frame.copy()
    illiquid.loc[frame.index[-5:], "Volume"] = 1.0
    assert "amihud" in read(illiquid, end).flags and read(illiquid, end).action == "skip"


def test_gauges_ignore_future_bars():
    frame, end = minutes(until="15:00")
    cut = end - pd.Timedelta("60min")
    assert read(frame, cut) == read(frame[frame.index < cut], cut)


def test_short_history_skips():
    frame, end = minutes(days=5)
    assert read(frame, end).flags == ("no_history",) and read(frame, end).action == "skip"


def test_entry_limit_sits_at_mid_plus_collar_and_allows_fractions():
    qty, price = entry_limit(90.0, 400.0, 10.0)
    assert price == 400.4 and 0 < qty < 1 and qty * price <= 90.0


def test_journal_scores_fill_against_arrival_mid(tmp_path):
    journal = Journal(tmp_path / "j.db")
    journal.record_order_ref("o1", "TSLA", "orb", "buy", None, 399.0, arrival_mid=400.0)
    journal.upsert_fill("o1", "2026-03-02T15:00:00+00:00", "TSLA", "orb", "buy", 400.4, 0.2, "2026-03-02T15:00:01+00:00")
    record = journal.slippage_records()[0]
    assert record.arrival_mid == 400.0 and record.slip_vs_mid_bps == pytest.approx(10.0)
    frame, end = minutes()
    journal.record_gauges("TSLA", "orb", end.isoformat(), "observe", True, read(frame, end), 400.0)
    assert journal._db.execute("SELECT COUNT(*) FROM gauges").fetchone()[0] == 1
