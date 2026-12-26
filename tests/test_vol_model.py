"""Tests for causal HAR-RV volatility forecasting model and condor integration."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trader.options_condor import backtest_weekly_condor
from trader.vol_model import (
    HAR_COLS,
    available_full_cols,
    build_vol_features,
    evaluate_vol_forecasts,
    walk_forward_vol_forecast,
)


def _synthetic_garch_closes(n: int = 750, seed: int = 11) -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-02", periods=n)
    var = np.empty(n, dtype=float)
    rets = np.empty(n, dtype=float)
    var[0] = (0.18 / np.sqrt(252.0)) ** 2
    omega = (0.15 / np.sqrt(252.0)) ** 2 * 0.05
    alpha, beta = 0.10, 0.85
    for t in range(n):
        if t > 0:
            var[t] = omega + alpha * (rets[t - 1] ** 2) + beta * var[t - 1]
        rets[t] = rng.normal(0.0002, np.sqrt(var[t]))
    closes = pd.Series(100.0 * np.exp(np.cumsum(rets)), index=idx)
    # Noisy implied vol roughly 3 pts above conditional vol
    iv30 = pd.Series(np.sqrt(var * 252.0) + 0.03 + rng.normal(0.0, 0.01, size=n), index=idx).clip(0.08, 1.5)
    return closes, iv30


def test_vol_model_strict_causality():
    closes, iv30 = _synthetic_garch_closes(n=450, seed=5)
    feats_full = build_vol_features(closes, iv30=iv30)
    fc_full = walk_forward_vol_forecast(feats_full, feature_cols=HAR_COLS, min_train=180, refit_every=15, horizon=10)

    for cut in (320, 380, 420):
        feats_cut = build_vol_features(closes.iloc[:cut], iv30=iv30.iloc[:cut])
        fc_cut = walk_forward_vol_forecast(feats_cut, feature_cols=HAR_COLS, min_train=180, refit_every=15, horizon=10)
        pd.testing.assert_series_equal(fc_cut, fc_full.iloc[:cut])


def test_har_beats_naive_rv20_on_persistent_vol():
    closes, iv30 = _synthetic_garch_closes(n=900, seed=21)
    feats = build_vol_features(closes, iv30=iv30)
    har_fc = walk_forward_vol_forecast(feats, feature_cols=HAR_COLS, min_train=252, refit_every=21, horizon=10)
    full_cols = available_full_cols(feats)
    full_fc = walk_forward_vol_forecast(feats, feature_cols=full_cols, min_train=252, refit_every=21, horizon=10)

    stats = evaluate_vol_forecasts(
        feats["target_rv10_fwd"],
        {"rv20": feats["rv20"], "iv30": feats["iv30"], "har_rv": har_fc, "har_full": full_fc},
        benchmark_key="rv20",
    )
    by_name = {r["model"]: r for r in stats}
    assert by_name["har_rv"]["n"] > 400
    assert by_name["har_rv"]["rmse"] < by_name["rv20"]["rmse"]
    assert by_name["har_rv"]["r2"] > by_name["rv20"]["r2"]
    assert by_name["har_rv"]["dm_t_vs_bench"] > 0.0


def test_condor_backtest_accepts_har_vol_filter():
    closes, iv30 = _synthetic_garch_closes(n=450, seed=3)
    vxn_pct = (iv30 + 0.04) * 100.0
    res_har = backtest_weekly_condor(closes, vxn_pct, sleeve_usd=10_000.0, width=5.0, vol_filter_mode="har")
    res_all = backtest_weekly_condor(closes, vxn_pct, sleeve_usd=10_000.0, width=5.0, vol_filter_mode="always")
    assert res_har.weeks_traded > 0
    assert res_har.weeks_skipped > res_all.weeks_skipped
    with pytest.raises(Exception, match="vol_filter_mode"):
        backtest_weekly_condor(closes, vxn_pct, vol_filter_mode="bogus")
