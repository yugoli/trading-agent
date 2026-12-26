"""Causal volatility forecasting model: HAR-RV + jumps/downside/VIX-term vs IV30 (Prompt 12).

Pure numpy/pandas/stdlib (no scipy/sklearn). Strictly causal with embargoed expanding-window
Ridge regression in log-volatility space: when predicting E[RV10] at bar t, the model only
fits on rows <= t - horizon whose forward 10-day realized volatility is fully known by t.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from trader.verifier import _newey_west_std

HAR_COLS: tuple[str, ...] = ("rv1", "rv5", "rv22")
FULL_OPTIONAL_COLS: tuple[str, ...] = ("rv5_down", "rv_jump", "vov20", "iv30", "term_slope", "vvix", "spy_rv5")
LOG_TRANSFORM_COLS: frozenset[str] = frozenset(
    {"rv1", "rv5", "rv20", "rv22", "rv5_down", "rv_jump", "vov20", "iv30", "vvix", "spy_rv5"}
)
DEFAULT_HORIZON = 10


def _normalize_date_index(idx: pd.Index) -> pd.DatetimeIndex:
    dt_idx = pd.DatetimeIndex(pd.to_datetime(idx))
    if dt_idx.tz is not None:
        dt_idx = dt_idx.tz_localize(None)
    return dt_idx.normalize()


def _causal_align(series: pd.Series, target_dates: pd.DatetimeIndex, *, max_gap_days: int = 5) -> pd.Series:
    """Backward merge_asof alignment so values at date t never peek ahead."""
    clean = series.dropna().copy()
    if clean.empty:
        return pd.Series(np.nan, index=target_dates, dtype=float)
    right = pd.DataFrame({"d": _normalize_date_index(clean.index), "v": clean.to_numpy(dtype=float)})
    right = right.drop_duplicates(subset=["d"], keep="last").sort_values("d")
    left = pd.DataFrame({"d": target_dates, "_pos": np.arange(len(target_dates))}).sort_values("d", kind="mergesort")
    merged = pd.merge_asof(left, right, on="d", direction="backward", tolerance=pd.Timedelta(days=max_gap_days))
    merged = merged.sort_values("_pos")
    return pd.Series(merged["v"].to_numpy(dtype=float), index=target_dates)


def build_vol_features(
    closes: pd.Series,
    *,
    iv30: pd.Series | None = None,
    vix_term: pd.DataFrame | None = None,
    market_closes: pd.Series | None = None,
    horizon: int = DEFAULT_HORIZON,
) -> pd.DataFrame:
    """Build strictly causal daily volatility features plus forward target `target_rv10_fwd`.

    Input prices are assumed strictly positive daily closes. If `iv30` or `VVIX` values exceed 1.5,
    they are interpreted as percentage points (e.g. 20.0 -> 0.20) and divided by 100.
    """
    c = closes.dropna().astype(float).sort_index()
    norm_dates = _normalize_date_index(c.index)
    vals = c.to_numpy(dtype=float)
    log_ret = np.full(len(vals), np.nan, dtype=float)
    valid_pair = (vals[1:] > 0.0) & (vals[:-1] > 0.0)
    log_ret[1:] = np.where(valid_pair, np.log(vals[1:] / vals[:-1]), np.nan)
    r = pd.Series(log_ret, index=c.index, dtype=float)
    r2 = r * r

    rv1 = np.sqrt(252.0) * r.abs()
    rv5 = np.sqrt(r2.rolling(5, min_periods=5).mean() * 252.0)
    rv20 = np.sqrt(r2.rolling(20, min_periods=20).mean() * 252.0)
    rv22 = np.sqrt(r2.rolling(22, min_periods=22).mean() * 252.0)

    r_neg = r.clip(upper=0.0)
    rv5_down = np.sqrt((r_neg * r_neg).rolling(5, min_periods=5).mean() * 252.0)

    # Barndorff-Nielsen & Shephard realized bipower variation (5d) & jump component
    bp_prod = r.abs() * r.abs().shift(1)
    bpv5_var = (math.pi / 2.0) * 252.0 * bp_prod.rolling(5, min_periods=5).mean()
    rv5_var = rv5 * rv5
    rv_jump = np.sqrt((rv5_var - bpv5_var).clip(lower=0.0))

    vov20 = rv5.rolling(20, min_periods=20).std(ddof=1)

    # Forward target: strictly realized on [t+1 .. t+horizon]
    fwd_var = r2.rolling(horizon, min_periods=horizon).mean().shift(-horizon) * 252.0
    target_fwd = np.sqrt(fwd_var)

    df = pd.DataFrame(
        {
            "rv1": rv1,
            "rv5": rv5,
            "rv20": rv20,
            "rv22": rv22,
            "rv5_down": rv5_down,
            "rv_jump": rv_jump,
            "vov20": vov20,
            "target_rv10_fwd": target_fwd,
        },
        index=c.index,
    )

    if iv30 is not None and not iv30.dropna().empty:
        iv_s = iv30.dropna().astype(float)
        if float(iv_s.median()) > 1.5:
            iv_s = iv_s / 100.0
        df["iv30"] = _causal_align(iv_s, norm_dates).to_numpy(dtype=float)

    if vix_term is not None and not vix_term.empty:
        vt = vix_term.copy()
        if "VIX" in vt.columns and "VIX3M" in vt.columns:
            vix_s = pd.to_numeric(vt["VIX"], errors="coerce")
            vix3m_s = pd.to_numeric(vt["VIX3M"], errors="coerce")
            slope = (vix3m_s - vix_s) / 100.0
            df["term_slope"] = _causal_align(slope, norm_dates).to_numpy(dtype=float)
            if "iv30" not in df.columns:
                df["iv30"] = _causal_align(vix_s / 100.0, norm_dates).to_numpy(dtype=float)
        if "VVIX" in vt.columns:
            vvix_s = pd.to_numeric(vt["VVIX"], errors="coerce")
            if not vvix_s.dropna().empty:
                df["vvix"] = _causal_align(vvix_s / 100.0, norm_dates).to_numpy(dtype=float)

    if market_closes is not None and not market_closes.dropna().empty:
        mc = market_closes.dropna().astype(float).sort_index()
        mr = np.log(mc / mc.shift(1))
        m_rv5 = np.sqrt((mr * mr).rolling(5, min_periods=5).mean() * 252.0)
        df["spy_rv5"] = _causal_align(m_rv5, norm_dates).to_numpy(dtype=float)

    return df


def _transform_feature_matrix(features: pd.DataFrame, feature_cols: Sequence[str]) -> np.ndarray:
    cols = []
    for col in feature_cols:
        arr = features[col].to_numpy(dtype=np.float64)
        if col in LOG_TRANSFORM_COLS:
            arr = np.log(np.clip(arr, 1e-4, 5.0))
        cols.append(arr)
    return np.column_stack(cols)


def available_full_cols(features: pd.DataFrame, *, min_valid_frac: float = 0.50) -> tuple[str, ...]:
    """Return HAR + available auxiliary feature columns with sufficient non-NaN coverage."""
    out = list(HAR_COLS)
    n = max(len(features), 1)
    for col in FULL_OPTIONAL_COLS:
        if col in features.columns and (features[col].notna().sum() / n) >= min_valid_frac:
            out.append(col)
    return tuple(out)


def walk_forward_vol_forecast(
    features: pd.DataFrame,
    *,
    feature_cols: Sequence[str] = HAR_COLS,
    target_col: str = "target_rv10_fwd",
    min_train: int = 252,
    refit_every: int = 21,
    horizon: int = DEFAULT_HORIZON,
    ridge_alpha: float = 1.0,
) -> pd.Series:
    """Expanding-window Ridge OLS in log-vol space with strict `horizon`-bar embargo.

    At bar t, only observations s <= t - horizon (whose forward RV window ends on/before t)
    are eligible for fitting. Standardization statistics (mean, std) are train-only.
    """
    n = len(features)
    preds = np.full(n, np.nan, dtype=np.float64)
    missing = [c for c in feature_cols if c not in features.columns]
    if missing:
        raise ValueError(f"missing feature columns: {missing}")
    if target_col not in features.columns:
        raise ValueError(f"missing target column: {target_col}")
    if n <= min_train + horizon:
        return pd.Series(preds, index=features.index, name="e_rv10")

    x_all = _transform_feature_matrix(features, feature_cols)
    y_raw = features[target_col].to_numpy(dtype=np.float64)
    y_log = np.log(np.clip(y_raw, 1e-3, 5.0))
    row_ok_x = np.all(np.isfinite(x_all), axis=1)
    row_ok_train = row_ok_x & np.isfinite(y_log) & np.isfinite(y_raw)

    p = len(feature_cols)
    reg = np.zeros((p + 1, p + 1), dtype=np.float64)
    for j in range(1, p + 1):
        reg[j, j] = float(ridge_alpha)

    beta: np.ndarray | None = None
    mu_x: np.ndarray | None = None
    sd_x: np.ndarray | None = None
    last_fit = -10**9

    for t in range(min_train, n):
        if not row_ok_x[t]:
            continue
        if beta is None or (t - last_fit) >= refit_every:
            end_train = t - horizon + 1  # rows 0 .. t - horizon inclusive
            if end_train <= 0:
                continue
            mask = row_ok_train[:end_train]
            if int(mask.sum()) < min(min_train, 60):
                continue
            x_tr = x_all[:end_train][mask]
            y_tr = y_log[:end_train][mask]
            mu_x = x_tr.mean(axis=0)
            sd_x = x_tr.std(axis=0, ddof=0)
            sd_x = np.where(sd_x > 1e-8, sd_x, 1.0)
            xz = (x_tr - mu_x) / sd_x
            design = np.column_stack((np.ones(len(xz), dtype=np.float64), xz))
            beta = np.linalg.solve(design.T @ design + reg, design.T @ y_tr)
            last_fit = t

        if beta is not None and mu_x is not None and sd_x is not None:
            xz_t = (x_all[t] - mu_x) / sd_x
            pred_log = float(beta[0] + xz_t @ beta[1:])
            preds[t] = float(np.clip(math.exp(pred_log), 0.02, 3.0))

    return pd.Series(preds, index=features.index, name="e_rv10")


def _dm_t_stat(loss_bench: np.ndarray, loss_model: np.ndarray, *, max_lag: int) -> float:
    """Diebold-Mariano t-stat on (loss_bench - loss_model); positive means model beats benchmark."""
    diff = loss_bench - loss_model
    n = len(diff)
    if n < 20:
        return 0.0
    sd = float(_newey_west_std(diff[:, None], max_lag=max_lag)[0])
    if sd <= 1e-12:
        return 0.0
    return float(math.sqrt(n) * diff.mean() / sd)


def evaluate_vol_forecasts(
    target: pd.Series,
    forecasts: dict[str, pd.Series],
    *,
    benchmark_key: str = "rv20",
    dm_lag: int = DEFAULT_HORIZON,
) -> list[dict[str, Any]]:
    """Score aligned OOS forecasts with R^2, MAE, RMSE, QLIKE, and Diebold-Mariano t-stat."""
    df = pd.DataFrame({"target": target, **forecasts}).dropna()
    if df.empty:
        return []
    y = df["target"].to_numpy(dtype=np.float64)
    y_var = np.maximum(y * y, 1e-8)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    bench_err2 = None
    if benchmark_key in df.columns:
        b = df[benchmark_key].to_numpy(dtype=np.float64)
        bench_err2 = (y - b) ** 2

    rows: list[dict[str, Any]] = []
    for name in forecasts:
        f = np.clip(df[name].to_numpy(dtype=np.float64), 1e-4, 5.0)
        err = y - f
        err2 = err * err
        f_var = f * f
        ratio = y_var / f_var
        r2 = 1.0 - float(np.sum(err2)) / ss_tot if ss_tot > 0 else 0.0
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err2)))
        qlike = float(np.mean(ratio - np.log(ratio) - 1.0))
        dm_t = 0.0 if (bench_err2 is None or name == benchmark_key) else _dm_t_stat(bench_err2, err2, max_lag=dm_lag)
        rows.append(
            {
                "model": name,
                "n": int(len(df)),
                "r2": round(r2, 4),
                "mae": round(mae, 4),
                "rmse": round(rmse, 4),
                "qlike": round(qlike, 4),
                "dm_t_vs_bench": round(dm_t, 2),
            }
        )
    return rows
