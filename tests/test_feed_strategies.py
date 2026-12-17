"""Offline tests for VIX term/VRP and CFTC crowding history caches and daily strategies."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from trader import strategies  # noqa: F401
from trader.market_feeds import (
    cftc_causal_percentiles,
    cftc_series_for_symbol,
    load_cftc_tff_history,
    load_vix_term_history,
    parse_cftc_tff_history,
    refresh_cftc_history,
    refresh_vix_term_history,
)
from trader.strategies.cftc_crowding import cftc_crowding_pair_targets, cftc_crowding_targets
from trader.strategies.vix_vrp_timing import (
    vix_term_pair_targets,
    vix_term_reversion_targets,
    vix_vrp_targets,
)
from trader.strategy import REGISTRY, target_positions
from trader.verifier import permute_bars


def _daily_bars(n: int = 140, *, start: str = "2026-01-02", drift: float = 0.001, seed: int = 1) -> pd.DataFrame:
    idx = pd.bdate_range(start, periods=n, tz="America/New_York")
    rng = np.random.default_rng(seed)
    rets = rng.normal(drift, 0.004, size=n)
    close = 100.0 * np.cumprod(1.0 + rets)
    open_ = np.concatenate([[100.0], close[:-1]])
    high = np.maximum(open_, close) * 1.002
    low = np.minimum(open_, close) * 0.998
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": np.full(n, 1_000_000.0)},
        index=idx,
    )


def test_vix_term_history_cache_round_trip(tmp_path):
    idx = pd.bdate_range("2026-01-02", periods=5)
    raw_df = pd.DataFrame(
        {
            "VIX9D": [14.0, 15.0, 18.0, 16.0, 14.5],
            "VIX": [16.0, 16.5, 17.0, 16.0, 15.5],
            "VIX3M": [18.0, 18.5, 18.2, 18.0, 18.0],
        },
        index=idx,
    )
    csv_path = tmp_path / "vix_term_history.csv"
    with patch("trader.market_feeds.fetch_vix_term_history", return_value=raw_df):
        out = refresh_vix_term_history(path=csv_path, cache_dir=tmp_path)
    assert out["ratio_vix_3m"].iloc[0] == pytest.approx(16.0 / 18.0)
    assert out["ratio_9d_vix"].iloc[2] == pytest.approx(18.0 / 17.0)

    loaded = load_vix_term_history(csv_path)
    assert len(loaded) == 5
    assert loaded["ratio_vix_3m"].iloc[-1] == pytest.approx(15.5 / 18.0)
    assert load_vix_term_history(tmp_path / "missing.csv").empty


def test_cftc_history_parse_causal_percentiles_and_friday_lag(tmp_path):
    # 55 Tuesday reports ending 2026-12-08 -> available_date is Friday 2026-12-11
    tuesdays = pd.date_range("2025-11-25", periods=55, freq="W-TUE")
    rows = [
        {
            "report_date_as_yyyy_mm_dd": d.strftime("%Y-%m-%d"),
            "lev_money_positions_long": 100_000 + (i * 100 if i < 54 else 50_000),
            "lev_money_positions_short": 80_000,
            "open_interest_all": 500_000,
        }
        for i, d in enumerate(tuesdays)
    ]
    parsed = parse_cftc_tff_history("E-mini S&P 500", "13874A", rows)
    assert parsed["report_date"].iloc[-1] == "2026-12-08"
    assert parsed["available_date"].iloc[-1] == "2026-12-11"

    pct_df = cftc_causal_percentiles(parsed, window_weeks=156, min_weeks=52)
    assert pct_df["pctile_3y"].iloc[:51].isna().all()
    assert pct_df["pctile_3y"].iloc[-1] == pytest.approx(100.0)

    # Mutating future row must not change earlier percentile
    alt = parsed.copy()
    alt.loc[alt.index[-1], "net"] = -999_999
    pct_alt = cftc_causal_percentiles(alt, window_weeks=156, min_weeks=52)
    assert pct_alt["pctile_3y"].iloc[-2] == pct_df["pctile_3y"].iloc[-2]

    # Round-trip refresh & missing file check
    csv_path = tmp_path / "cftc_tff_history.csv"
    with patch("trader.market_feeds.cached_json", return_value=rows):
        saved = refresh_cftc_history(["E-mini S&P 500"], path=csv_path, cache_dir=tmp_path)
    assert len(saved) == 55
    loaded = load_cftc_tff_history(csv_path)
    assert loaded["pctile_3y"].iloc[-1] == pytest.approx(100.0)
    assert load_cftc_tff_history(tmp_path / "missing.csv").empty


def test_cftc_friday_release_lag_prevents_midweek_lookahead(tmp_path):
    # Steady uptrend bars from Jun 2026 through Dec 15 2026
    idx = pd.bdate_range("2026-06-01", "2026-12-15", tz="America/New_York")
    close = np.linspace(100.0, 140.0, len(idx))
    bars = pd.DataFrame(
        {"Open": close, "High": close + 0.2, "Low": close - 0.2, "Close": close, "Volume": 1_000_000.0},
        index=idx,
    )
    bars.attrs["symbol"] = "SPY"

    # Build CFTC CSV with prior 53 weeks at pctile ~50, then Tuesday 2026-12-08 jumps to 100th pctile
    # available_date for 2026-12-08 is Friday 2026-12-11
    tuesdays = pd.date_range("2025-12-02", periods=54, freq="W-TUE")
    cftc_rows = []
    for i, d in enumerate(tuesdays):
        net = 10_000 if i < 53 else 90_000
        pct = 50.0 if i < 53 else 95.0
        cftc_rows.append({
            "market": "E-mini S&P 500",
            "code": "13874A",
            "report_date": d.strftime("%Y-%m-%d"),
            "available_date": (d + pd.Timedelta(days=3)).strftime("%Y-%m-%d"),
            "long": 100_000 + net,
            "short": 100_000,
            "open_interest": 500_000,
            "net": net,
            "net_pct_oi": net / 5000.0,
            "pctile_3y": pct,
        })
    csv_path = tmp_path / "cftc.csv"
    pd.DataFrame(cftc_rows).to_csv(csv_path, index=False)

    ser = cftc_series_for_symbol("SPY", path=csv_path)
    with patch("trader.strategies.cftc_crowding.cftc_series_for_symbol", return_value=ser):
        out = cftc_crowding_targets(bars, filtered=False)

    # Tue Dec 8, Wed Dec 9, Thu Dec 10 still see prior 50.0 pctile (<90) -> hold 1.0
    for d in ("2026-12-08", "2026-12-09", "2026-12-10"):
        assert out.loc[f"{d} 00:00:00-05:00"] == 1.0
    # Fri Dec 11 (15:30 ET release -> Fri close) & Mon Dec 14 see 95.0 (>=90) -> exit 0.0
    for d in ("2026-12-11", "2026-12-14"):
        assert out.loc[f"{d} 00:00:00-05:00"] == 0.0


def test_vix_vrp_timing_and_pair_regimes():
    bars = _daily_bars(n=70, drift=0.001, seed=2)
    bars["Vix"] = 25.0  # IV^2 = 0.0625 >> RV^2 (~0.004)
    bars["Vix3mRatio"] = 0.90
    # Bars 45..54 flip into backwardation (ratio 1.06); bars 55..69 drop Vix below realized vol
    bars.iloc[45:55, bars.columns.get_loc("Vix3mRatio")] = 1.06
    bars.iloc[55:, bars.columns.get_loc("Vix")] = 1.0

    out = vix_vrp_targets(bars, filtered=False)
    assert (out.iloc[25:45] == 1.0).all()
    assert (out.iloc[45:55] == 0.0).all()
    assert (out.iloc[55:] == 0.0).all()

    # Pair strategy: +1.0 in contango (<=0.98) + VRP>0, 0.0 in neutral (0.98..1.03 or VRP<=0), -1.0 in backwardation (>1.03)
    bars.iloc[40:45, bars.columns.get_loc("Vix3mRatio")] = 1.00
    pair_out = vix_term_pair_targets(bars)
    assert (pair_out.iloc[25:40] == 1.0).all()
    assert (pair_out.iloc[40:45] == 0.0).all()
    assert (pair_out.iloc[45:55] == -1.0).all()
    assert (pair_out.iloc[55:] == 0.0).all()


def test_vix_term_reversion_entry_exit_time_stop_and_panic_skip():
    idx = pd.bdate_range("2026-01-05", periods=15, tz="America/New_York")
    close = np.full(15, 100.0)
    # Day 2 down day while VIX9D/VIX > 1.0 -> enters; stays flat below prior high for 6 days -> time stop at bar 7
    close[2] = 99.0
    close[3:10] = 98.8
    # Day 10 down day with VIX >= 35 -> skipped
    close[10] = 97.0
    bars = pd.DataFrame(
        {
            "Open": close,
            "High": close + 0.3,
            "Low": close - 0.3,
            "Close": close,
            "Volume": 1_000_000.0,
            "Vix": [20.0] * 10 + [38.0] * 5,
            "Vix9dRatio": [0.96, 0.96, 1.05, 0.98, 0.98, 0.98, 0.98, 0.98, 0.98, 0.98, 1.10, 0.96, 0.96, 0.96, 0.96],
        },
        index=idx,
    )
    out = vix_term_reversion_targets(bars, filtered=False)
    assert out.iloc[2] == 1.0
    assert (out.iloc[2:7] == 1.0).all()
    assert out.iloc[7] == 0.0  # 5-session time stop
    assert out.iloc[10] == 0.0  # skipped because VIX >= 35


def test_cftc_crowding_and_pair_regimes():
    idx = pd.bdate_range("2026-01-02", periods=140, tz="America/New_York")
    close = np.concatenate([
        np.linspace(100.0, 125.0, 120),  # uptrend > SMA100
        np.linspace(105.0, 95.0, 20),    # breaks below SMA100 (~114.5) immediately
    ])
    pctile = np.full(140, 50.0)
    pctile[110:120] = 94.0  # crowded long pause during uptrend
    pctile[120:130] = 90.0  # crowded long during downtrend -> pair shorts (-1.0)
    pctile[130:] = 10.0     # short-crowded bounce test

    bars = pd.DataFrame(
        {"Open": close, "High": close + 0.2, "Low": close - 0.2, "Close": close, "Volume": 1_000_000.0, "CftcPctile": pctile},
        index=idx,
    )
    # Turn bars 135..139 above SMA10 so short-crowded bounce triggers
    bars.iloc[135:, bars.columns.get_loc("Close")] = 115.0
    bars.iloc[135:, bars.columns.get_loc("Open")] = 115.0

    long_out = cftc_crowding_targets(bars, filtered=False)
    assert (long_out.iloc[100:110] == 1.0).all()
    assert (long_out.iloc[110:130] == 0.0).all()
    assert (long_out.iloc[135:] == 1.0).all()

    pair_out = cftc_crowding_pair_targets(bars)
    assert (pair_out.iloc[100:110] == 1.0).all()
    assert (pair_out.iloc[110:120] == 0.0).all()
    assert (pair_out.iloc[120:130] == -1.0).all()
    assert (pair_out.iloc[135:] == 1.0).all()


@pytest.mark.parametrize(
    "strat_name",
    ["vix_vrp_timing", "vix_term_reversion", "vix_term_pair", "cftc_crowding", "cftc_crowding_pair"],
)
def test_new_strategies_causal_with_active_signals(strat_name):
    bars = _daily_bars(n=140, drift=0.001, seed=5)
    rng = np.random.default_rng(11)
    bars["Vix"] = rng.uniform(14.0, 28.0, size=140)
    bars["Vix3mRatio"] = rng.uniform(0.85, 1.08, size=140)
    bars["Vix9dRatio"] = rng.uniform(0.90, 1.08, size=140)
    bars["CftcPctile"] = rng.uniform(5.0, 96.0, size=140)

    spec = REGISTRY[strat_name]
    full = target_positions(spec, bars)
    for cut in (40, 80, 125):
        partial = target_positions(spec, bars.iloc[:cut])
        pd.testing.assert_series_equal(partial, full.iloc[:cut])


def test_permute_bars_preserves_attrs():
    bars = _daily_bars(n=20)
    bars.attrs["symbol"] = "TLT"
    bars.attrs["custom"] = "keep"
    permuted = permute_bars(bars, np.random.default_rng(7))
    assert permuted.attrs["symbol"] == "TLT"
    assert permuted.attrs["custom"] == "keep"
