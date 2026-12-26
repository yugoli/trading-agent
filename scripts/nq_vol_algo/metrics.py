"""Metrics, statistical tests, breakdowns, Monte Carlo, and Deflated Sharpe."""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd

from scripts.nq_vol_algo.engine import TradeRecord

_NORMAL = NormalDist()
_EULER_GAMMA = 0.5772156649

# Author's reported yearly table (NQ futures, 1R = $500)
AUTHOR_YEARLY: dict[int, dict[str, float]] = {
    2010: {"frac_pnl": -5709, "frac_pf": 0.74, "whole_pnl": -9187, "whole_pf": 0.63},
    2011: {"frac_pnl": 3027, "frac_pf": 1.07, "whole_pnl": -3107, "whole_pf": 0.94},
    2012: {"frac_pnl": 14214, "frac_pf": 1.33, "whole_pnl": 7697, "whole_pf": 1.16},
    2013: {"frac_pnl": 5330, "frac_pf": 1.15, "whole_pnl": -356, "whole_pf": 0.99},
    2014: {"frac_pnl": 12225, "frac_pf": 1.33, "whole_pnl": 8987, "whole_pf": 1.23},
    2015: {"frac_pnl": 10295, "frac_pf": 1.25, "whole_pnl": 8300, "whole_pf": 1.19},
    2016: {"frac_pnl": 12728, "frac_pf": 1.28, "whole_pnl": 10002, "whole_pf": 1.21},
    2017: {"frac_pnl": 17985, "frac_pf": 1.51, "whole_pnl": 15472, "whole_pf": 1.42},
    2018: {"frac_pnl": 26072, "frac_pf": 1.64, "whole_pnl": 25691, "whole_pf": 1.61},
    2019: {"frac_pnl": 12952, "frac_pf": 1.34, "whole_pnl": 12094, "whole_pf": 1.30},
    2020: {"frac_pnl": 23471, "frac_pf": 1.59, "whole_pnl": 23676, "whole_pf": 1.59},
    2021: {"frac_pnl": 10263, "frac_pf": 1.24, "whole_pnl": 10861, "whole_pf": 1.25},
    2022: {"frac_pnl": 21373, "frac_pf": 1.45, "whole_pnl": 21796, "whole_pf": 1.46},
    2023: {"frac_pnl": 11220, "frac_pf": 1.26, "whole_pnl": 11881, "whole_pf": 1.27},
    2024: {"frac_pnl": 15779, "frac_pf": 1.38, "whole_pnl": 16040, "whole_pf": 1.38},
    2025: {"frac_pnl": 266, "frac_pf": 1.01, "whole_pnl": 2864, "whole_pf": 1.08},
    2026: {"frac_pnl": 8758, "frac_pf": 1.22, "whole_pnl": 6744, "whole_pf": 1.15},
}


def summarize_trades(
    trades: list[TradeRecord],
    daily_pnl: pd.Series,
    risk_unit_usd: float = 500.0,
) -> dict[str, Any]:
    n = len(trades)
    pnls = np.array([t.net_pnl for t in trades], dtype=np.float64) if n else np.array([], dtype=np.float64)
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]
    gross_win = float(np.sum(wins)) if len(wins) else 0.0
    gross_loss = float(np.abs(np.sum(losses))) if len(losses) else 0.0
    pf = gross_win / gross_loss if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0)

    total = float(np.sum(pnls)) if n else 0.0
    avg_trade = total / n if n else 0.0
    win_rate = (len(wins) / n * 100.0) if n else 0.0
    avg_win = float(np.mean(wins)) if len(wins) else 0.0
    avg_loss = float(np.mean(losses)) if len(losses) else 0.0

    # Daily equity curve & Sharpe (additive PnL since fixed 1R = $500 sizing)
    d_arr = daily_pnl.to_numpy(dtype=np.float64)
    n_days = len(d_arr)
    cum = np.cumsum(d_arr) if n_days else np.array([0.0])
    peak = np.maximum.accumulate(np.concatenate(([0.0], cum)))[1:]
    dd = peak - cum
    max_dd = float(np.max(dd)) if len(dd) else 0.0

    # Trade-level DD (author's worst DD may be trade-by-trade or daily)
    t_cum = np.cumsum(pnls) if n else np.array([0.0])
    t_peak = np.maximum.accumulate(np.concatenate(([0.0], t_cum)))[1:]
    max_dd_trade = float(np.max(t_peak - t_cum)) if n else 0.0

    sd = float(np.std(d_arr, ddof=1)) if n_days > 1 else 0.0
    sharpe = float(math.sqrt(252.0) * np.mean(d_arr) / sd) if sd > 0 else 0.0

    days_traded = len({t.date for t in trades})
    pct_days_traded = (days_traded / n_days * 100.0) if n_days else 0.0
    weeks = n_days / 5.0 if n_days else 1.0
    trades_per_wk = n / weeks if weeks > 0 else 0.0

    holds = np.array([t.exit_min - t.entry_min for t in trades], dtype=np.float64) if n else np.array([0.0])
    median_hold = float(np.median(holds)) if n else 0.0

    reasons = {"reading": 0, "eod": 0, "stop": 0, "target": 0, "trail": 0}
    for t in trades:
        reasons[t.exit_reason] = reasons.get(t.exit_reason, 0) + 1
    exit_pcts = {k: (v / n * 100.0 if n else 0.0) for k, v in reasons.items()}

    long_pnl = float(sum(t.net_pnl for t in trades if t.side == 1))
    short_pnl = float(sum(t.net_pnl for t in trades if t.side == -1))
    n_long = sum(1 for t in trades if t.side == 1)
    n_short = sum(1 for t in trades if t.side == -1)

    # MFE capture stats
    mfe_ge_1r = [t for t in trades if t.mfe_usd >= risk_unit_usd]
    giveback_50_share = (
        sum(1 for t in mfe_ge_1r if t.net_pnl < 0.5 * t.mfe_usd) / len(mfe_ge_1r) * 100.0
        if mfe_ge_1r
        else 0.0
    )
    avg_mfe_capture = (
        float(np.mean([t.net_pnl / t.mfe_usd for t in mfe_ge_1r])) * 100.0
        if mfe_ge_1r
        else 0.0
    )

    # t-stat on trade PnL
    t_stat = 0.0
    p_val_two = 1.0
    if n > 1:
        t_sd = float(np.std(pnls, ddof=1))
        if t_sd > 0:
            t_stat = float(avg_trade / (t_sd / math.sqrt(n)))
            p_val_two = 2.0 * (1.0 - _NORMAL.cdf(abs(t_stat)))

    return {
        "n_days": n_days,
        "days_traded": days_traded,
        "pct_days_traded": pct_days_traded,
        "trades": n,
        "trades_per_wk": trades_per_wk,
        "total_pnl": total,
        "pf": pf,
        "win_rate": win_rate,
        "avg_trade": avg_trade,
        "avg_trade_r": avg_trade / risk_unit_usd,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "max_dd_trade": max_dd_trade,
        "median_hold": median_hold,
        "exit_pcts": exit_pcts,
        "long_pnl": long_pnl,
        "short_pnl": short_pnl,
        "n_long": n_long,
        "n_short": n_short,
        "mfe_ge_1r_count": len(mfe_ge_1r),
        "giveback_50_share": giveback_50_share,
        "avg_mfe_capture_1r": avg_mfe_capture,
        "t_stat": t_stat,
        "p_val_two": p_val_two,
    }


def yearly_breakdown(
    trades: list[TradeRecord],
    daily_pnl: pd.Series,
    risk_unit_usd: float = 500.0,
) -> dict[int, dict[str, Any]]:
    years = sorted({d.year for d in daily_pnl.index})
    out: dict[int, dict[str, Any]] = {}
    for yr in years:
        yt = [t for t in trades if t.date.year == yr]
        yd = daily_pnl[[d.year == yr for d in daily_pnl.index]]
        out[yr] = summarize_trades(yt, yd, risk_unit_usd=risk_unit_usd)
    return out


def subperiod_slice(
    trades: list[TradeRecord],
    daily_pnl: pd.Series,
    y_start: int,
    y_end: int,
    risk_unit_usd: float = 500.0,
) -> dict[str, Any]:
    st = [t for t in trades if y_start <= t.date.year <= y_end]
    sd = daily_pnl[[y_start <= d.year <= y_end for d in daily_pnl.index]]
    return summarize_trades(st, sd, risk_unit_usd=risk_unit_usd)


def bucket_breakdowns(trades: list[TradeRecord], risk_unit_usd: float = 500.0) -> dict[str, list[dict[str, Any]]]:
    """Breakdowns by entry hour, risk bucket, and reading bucket."""
    def _agg(group: list[TradeRecord], label: str) -> dict[str, Any]:
        n = len(group)
        pnls = np.array([t.net_pnl for t in group], dtype=np.float64) if n else np.array([])
        w = pnls[pnls > 0]
        l = pnls[pnls <= 0]
        gw = float(np.sum(w)) if len(w) else 0.0
        gl = float(np.abs(np.sum(l))) if len(l) else 0.0
        pf = gw / gl if gl > 0 else (float("inf") if gw > 0 else 0.0)
        return {
            "bucket": label,
            "trades": n,
            "total_pnl": float(np.sum(pnls)) if n else 0.0,
            "avg_trade": float(np.mean(pnls)) if n else 0.0,
            "avg_r": float(np.mean(pnls) / risk_unit_usd) if n else 0.0,
            "win_rate": (len(w) / n * 100.0) if n else 0.0,
            "pf": pf,
        }

    # Entry hour (ET)
    by_hour = []
    for hr in range(9, 16):
        grp = [t for t in trades if (9 * 60 + 30 + t.entry_min) // 60 == hr]
        if grp:
            by_hour.append(_agg(grp, f"{hr:02d}:00-{hr:02d}:59"))

    # Risk buckets
    risk_edges = [(0.0, 0.6, "<0.6"), (0.6, 0.9, "0.6-0.9"), (0.9, 1.2, "0.9-1.2"), (1.2, 1.6, "1.2-1.6"), (1.6, 99.0, ">=1.6")]
    by_risk = [_agg([t for t in trades if lo <= t.entry_risk < hi], lbl) for lo, hi, lbl in risk_edges]

    # Reading buckets
    read_edges = [(0.0, 0.5, "0.0-0.5"), (0.5, 1.0, "0.5-1.0"), (1.0, 1.5, "1.0-1.5"), (1.5, 2.0, "1.5-2.0"), (2.0, 99.0, ">=2.0")]
    by_reading = [_agg([t for t in trades if lo <= t.entry_reading < hi], lbl) for lo, hi, lbl in read_edges]

    return {"by_hour": by_hour, "by_risk": by_risk, "by_reading": by_reading}


def bootstrap_mean_test(
    values: np.ndarray,
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, float]:
    """Non-parametric bootstrap CI and one-sided p-value (H0: mean <= 0)."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n < 2:
        return {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "p_one_sided": 1.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    obs = float(arr.mean())
    ci_lo, ci_hi = np.percentile(means, [2.5, 97.5])
    # Centered bootstrap null test
    centered = arr - obs
    null_means = centered[idx].mean(axis=1)
    p_one = float((np.sum(null_means >= obs) + 1) / (n_boot + 1))
    return {
        "mean": obs,
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
        "p_one_sided": p_one,
    }


def monte_carlo_dd(
    trade_pnls: np.ndarray,
    n_sims: int = 5000,
    seed: int = 42,
) -> dict[str, float]:
    """Reshuffle trade PnLs to get empirical drawdown distribution."""
    arr = np.asarray(trade_pnls, dtype=np.float64)
    n = len(arr)
    if n < 2:
        return {"p50": 0.0, "p75": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0}
    rng = np.random.default_rng(seed)
    dds = np.empty(n_sims, dtype=np.float64)
    for k in range(n_sims):
        perm = rng.permutation(arr)
        c = np.cumsum(perm)
        pk = np.maximum.accumulate(np.concatenate(([0.0], c)))[1:]
        dds[k] = float(np.max(pk - c))
    q = np.percentile(dds, [50, 75, 90, 95, 99])
    return {"p50": float(q[0]), "p75": float(q[1]), "p90": float(q[2]), "p95": float(q[3]), "p99": float(q[4])}


def deflated_sharpe_ratio(
    daily_pnl: pd.Series,
    n_trials: int,
    sr_trials_var: float | None = None,
) -> float:
    """Bailey & Lopez de Prado Deflated Sharpe Ratio (probability true SR > 0)."""
    r = daily_pnl.dropna().to_numpy(dtype=np.float64)
    t = len(r)
    if t < 10:
        return 0.0
    sd_s = float(np.std(r, ddof=1))
    sd_p = float(np.std(r, ddof=0))
    if sd_s == 0.0 or sd_p == 0.0:
        return 0.0
    mean = float(np.mean(r))
    sr = mean / sd_s
    g3 = float(np.mean((r - mean) ** 3) / (sd_p ** 3))
    g4 = float(np.mean((r - mean) ** 4) / (sd_p ** 4))
    var_sr = sr_trials_var if sr_trials_var is not None else 1.0 / t
    n = max(1, int(n_trials))
    sr0 = 0.0
    if n > 1:
        sr0 = math.sqrt(max(var_sr, 0.0)) * (
            (1.0 - _EULER_GAMMA) * _NORMAL.inv_cdf(1.0 - 1.0 / n)
            + _EULER_GAMMA * _NORMAL.inv_cdf(1.0 - 1.0 / (n * math.e))
        )
    denom = math.sqrt(max(1e-12, 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * (sr ** 2)))
    return float(_NORMAL.cdf((sr - sr0) * math.sqrt(t - 1) / denom))
