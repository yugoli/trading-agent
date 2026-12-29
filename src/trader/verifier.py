"""Two-stage strategy verifier: Deflated Sharpe, trial ledger, locked holdout, fold & neighbor checks.

Inspired by Kailua's Verifier design:
  - Fixed-date locked holdout (`config/verifier.json`): new data never leaks old holdout back into dev.
  - Honest trial counting: counts every trial in `registry/trials.jsonl` + tested ideas in `ideas.json`
    + `external_trials`, feeding Bailey & Lopez de Prado's Deflated Sharpe Ratio (DSR).
  - Rolling holdout touch budget (`holdout_touches_per_30d`) prevents overfitting the holdout.
  - Rules fingerprint (SHA-256 of `config/verifier.json` + this module) logged on every trial.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import inspect
import itertools
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd

from trader.backtest import DEFAULT_CASH, DEFAULT_COST_BPS, BacktestResult, run_backtest, split_locked
from trader.ideas import IDEAS_FILE, load_ideas
from trader.pair import run_pair_backtest
from trader.strategy import StrategySpec, target_positions

VERIFIER_RULES_PATH = Path("config/verifier.json")
TRIAL_LEDGER_PATH = Path("registry/trials.jsonl")

_NORMAL = NormalDist()
_EULER_GAMMA = 0.5772156649

REQUIRED_KEYS = {
    "holdout_start",
    "holdout_touches_per_30d",
    "external_trials",
    "dev.min_trades",
    "dev.min_sharpe",
    "dev.folds",
    "dev.min_positive_folds",
    "dev.min_deflated_sharpe",
    "dev.cost_stress_mult",
    "dev.min_neighbour_share",
    "dev.mcpt_permutations",
    "dev.mcpt_max_pvalue",
    "holdout.min_trades",
    "holdout.min_sharpe",
    "holdout.min_profit_factor",
    "holdout.min_deflated_sharpe",
    "holdout.worst_day_pct",
}

COACH_KEYS = (
    "ts", "strategy", "symbol", "cost_bps", "dev", "dev_sr_daily",
    "folds_sharpe", "dsr_dev", "n_trials", "dev_fails", "dev_passed",
    "cost_stress_return_pct", "delay_stress_return_pct", "ex_top_days",
    "daily_t", "distinct_entry_days", "years_to_t2", "random_entry",
    "neighbours", "mcpt", "mc_dd", "pool_cscv", "pool_spa", "rules_fingerprint",
)

TESTED_IDEA_STATUSES = frozenset({"backtested", "approved", "paper", "rejected", "retired"})


class VerifierError(ValueError):
    pass


def _get(mapping: dict[str, Any], dotted: str) -> Any:
    cur: Any = mapping
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def load_verifier_rules(path: Path = VERIFIER_RULES_PATH) -> dict[str, Any]:
    if not path.exists():
        raise VerifierError(f"verifier rules file missing: {path}")
    try:
        rules = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise VerifierError(f"invalid JSON in {path}: {error}") from error
    missing = [k for k in sorted(REQUIRED_KEYS) if _get(rules, k) is None]
    if missing:
        raise VerifierError(f"{path} missing required keys: {', '.join(missing)}")
    return rules


def rules_fingerprint(path: Path = VERIFIER_RULES_PATH) -> str:
    """SHA-256 prefix of the rules file + this verifier module, recorded on every trial."""
    h = hashlib.sha256()
    for p in (path, Path(__file__)):
        if p.exists():
            h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def strategy_fingerprint(spec: StrategySpec) -> str:
    """12-char SHA-256 digest capturing strategy identity, settings, and code."""
    h = hashlib.sha256()
    header = f"{spec.name}|{spec.timeframe}|{spec.session}|{spec.signed}\n"
    h.update(header.encode("utf-8"))
    try:
        src = inspect.getsource(spec.fn).replace("\r\n", "\n")
        h.update(src.encode("utf-8"))
    except (OSError, TypeError):
        code = getattr(spec.fn, "__code__", None)
        if code is not None:
            h.update(code.co_code)
            h.update(repr(code.co_consts).encode("utf-8"))
        else:
            h.update(repr(spec.fn).encode("utf-8"))
    return h.hexdigest()[:12]


def daily_sharpe(daily_returns: pd.Series) -> float | None:
    r = daily_returns.dropna()
    if len(r) < 2:
        return None
    sd = float(r.std(ddof=1))
    return float(r.mean() / sd) if sd > 0 else None


def expected_max_sharpe(
    n_trials: int,
    sr_trials_var: float,
    *,
    annualize: bool = True,
) -> float:
    """Expected maximum Sharpe ratio from luck alone across `n_trials` independent tries."""
    n = max(1, int(n_trials))
    if n <= 1 or sr_trials_var <= 0.0:
        return 0.0
    sr0_daily = math.sqrt(max(sr_trials_var, 0.0)) * (
        (1.0 - _EULER_GAMMA) * _NORMAL.inv_cdf(1.0 - 1.0 / n)
        + _EULER_GAMMA * _NORMAL.inv_cdf(1.0 - 1.0 / (n * math.e))
    )
    return sr0_daily * math.sqrt(252.0) if annualize else sr0_daily


def deflated_sharpe(
    daily_returns: pd.Series,
    n_trials: int,
    sr_trials_var: float | None = None,
) -> float:
    """Probability true Sharpe > 0 after accounting for `n_trials` tries (Bailey & Lopez de Prado).

    Uses per-day returns, skewness, and kurtosis. Returns a probability in [0, 1]; >= 0.95 is strong.
    """
    r = daily_returns.dropna()
    t = len(r)
    if t < 10:
        return 0.0
    sd_sample = float(r.std(ddof=1))
    sd_pop = float(r.std(ddof=0))
    if sd_sample == 0.0 or sd_pop == 0.0:
        return 0.0
    mean = float(r.mean())
    sr = mean / sd_sample
    g3 = float(((r - mean) ** 3).mean() / (sd_pop ** 3))
    g4 = float(((r - mean) ** 4).mean() / (sd_pop ** 4))
    var_sr = sr_trials_var if sr_trials_var is not None else 1.0 / t
    sr0 = expected_max_sharpe(n_trials, var_sr, annualize=False)
    denom = math.sqrt(max(1e-12, 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * (sr ** 2)))
    return float(_NORMAL.cdf((sr - sr0) * math.sqrt(t - 1) / denom))


def dsr_sensitivity(
    daily_returns: pd.Series,
    trial_counts: Sequence[int] = (50, 200, 1000),
    sr_trials_var: float | None = None,
) -> list[dict[str, float]]:
    """Evaluate DSR and expected luck-only annualized Sharpe across a ladder of trial counts."""
    r = daily_returns.dropna()
    t = len(r)
    var_sr = sr_trials_var if sr_trials_var is not None else (1.0 / max(t, 2))
    out: list[dict[str, float]] = []
    for n in trial_counts:
        out.append(
            {
                "n_trials": int(n),
                "dsr": round(deflated_sharpe(r, n_trials=int(n), sr_trials_var=var_sr), 4),
                "luck_sharpe_ann": round(expected_max_sharpe(int(n), var_sr, annualize=True), 3),
            }
        )
    return out


@dataclass(frozen=True)
class MonteCarloDDResult:
    """Trade-sequence reshuffle Monte Carlo drawdown audit (Prompt 2)."""

    n_trades: int
    n_sims: int
    real_max_dd_pct: float  # positive %
    median_dd_pct: float    # positive %
    p95_dd_pct: float       # worst-5% orderings, positive %
    p99_dd_pct: float       # worst-1% orderings, positive %
    dd_ratio_p95: float     # p95_dd_pct / real_max_dd_pct (0.0 if real == 0)


def monte_carlo_trade_dd(
    trade_returns: Sequence[float],
    *,
    n_sims: int = 1000,
    seed: int = 42,
) -> MonteCarloDDResult:
    """Reshuffle trade returns (decimal fractions, e.g. 0.02 = +2%) to measure sequencing DD risk."""
    r = np.asarray([float(x) for x in trade_returns if math.isfinite(float(x))], dtype=np.float64)
    n = len(r)
    if n < 2 or n_sims <= 0:
        return MonteCarloDDResult(n_trades=n, n_sims=max(0, int(n_sims)), real_max_dd_pct=0.0, median_dd_pct=0.0, p95_dd_pct=0.0, p99_dd_pct=0.0, dd_ratio_p95=0.0)

    mults = np.clip(1.0 + r, 1e-3, None)
    eq_real = np.cumprod(mults)
    peaks_real = np.maximum.accumulate(np.concatenate(([1.0], eq_real)))[1:]
    real_dd = float(np.max((peaks_real - eq_real) / peaks_real) * 100.0)

    rng = np.random.default_rng(seed)
    dds = np.empty(n_sims, dtype=np.float64)
    batch = max(1, min(n_sims, max(50, 200_000 // max(n, 1))))
    for start in range(0, n_sims, batch):
        b = min(batch, n_sims - start)
        perms = np.empty((b, n), dtype=np.float64)
        for i in range(b):
            perms[i] = mults[rng.permutation(n)]
        eq_b = np.cumprod(perms, axis=1)
        peaks_b = np.maximum.accumulate(np.concatenate((np.ones((b, 1)), eq_b), axis=1), axis=1)[:, 1:]
        dds[start : start + b] = np.max((peaks_b - eq_b) / peaks_b, axis=1) * 100.0

    med = float(np.median(dds))
    p95 = float(np.percentile(dds, 95))
    p99 = float(np.percentile(dds, 99))
    ratio = (p95 / real_dd) if real_dd > 1e-9 else 0.0
    return MonteCarloDDResult(
        n_trades=n,
        n_sims=n_sims,
        real_max_dd_pct=round(real_dd, 2),
        median_dd_pct=round(med, 2),
        p95_dd_pct=round(p95, 2),
        p99_dd_pct=round(p99, 2),
        dd_ratio_p95=round(ratio, 2),
    )


@dataclass(frozen=True)
class CSCVResult:
    """Combinatorially Symmetric Cross-Validation (Bailey et al. 2014) overfitting audit."""

    pbo: float                  # Probability of Backtest Overfitting in [0, 1]
    n_blocks: int               # S even blocks used
    n_combinations: int         # C(S, S/2) train/test splits evaluated
    n_variants: int             # M columns in return matrix
    median_oos_rank_pct: float  # Median OOS rank percentile of IS-best variant (0..100, >50 good)
    prob_oos_loss: float        # Share of splits where IS-best has OOS Sharpe <= 0


def cscv_pbo(
    returns_matrix: pd.DataFrame,
    *,
    n_blocks: int | None = None,
) -> CSCVResult:
    """Compute Probability of Backtest Overfitting (PBO) via CSCV on a T x M daily return matrix.

    Splits T observations into S even blocks (default: 16 if T>=800, 12 if T>=480, 8 if T>=160, else 4),
    evaluates all C(S, S/2) train/test splits, selects the highest-Sharpe variant on train, and computes
    the fraction of splits where it lands in the worse half (rank <= median) on test.
    """
    mat = returns_matrix.dropna(how="all").fillna(0.0).to_numpy(dtype=np.float64)
    t_total, m = mat.shape
    if m < 2:
        raise VerifierError(f"CSCV requires at least 2 variants, got {m}")

    if n_blocks is None:
        if t_total >= 800:
            s = 16
        elif t_total >= 480:
            s = 12
        elif t_total >= 160:
            s = 8
        else:
            s = 4
    else:
        s = int(n_blocks)
        if s < 4 or s % 2 != 0:
            raise VerifierError(f"n_blocks must be an even integer >= 4, got {s}")

    block_len = t_total // s
    if block_len < 5:
        raise VerifierError(f"too few observations ({t_total}) for {s} CSCV blocks")

    # Use most recent s * block_len rows so all S blocks have identical length
    mat = mat[t_total - s * block_len :]
    blocks = mat.reshape(s, block_len, m)
    sum_b = blocks.sum(axis=1)              # (S, M)
    sumsq_b = (blocks * blocks).sum(axis=1) # (S, M)
    tot_sum = sum_b.sum(axis=0)             # (M,)
    tot_sumsq = sumsq_b.sum(axis=0)         # (M,)

    half = s // 2
    n_half = half * block_len
    combos = list(itertools.combinations(range(s), half))
    n_combos = len(combos)

    oos_rank_pcts = np.empty(n_combos, dtype=np.float64)
    oos_sharpes = np.empty(n_combos, dtype=np.float64)

    chunk = 2048
    for start in range(0, n_combos, chunk):
        sub = combos[start : start + chunk]
        c_len = len(sub)
        mask = np.zeros((c_len, s), dtype=np.float64)
        for row_i, idxs in enumerate(sub):
            mask[row_i, list(idxs)] = 1.0

        tr_sum = mask @ sum_b
        tr_sumsq = mask @ sumsq_b
        te_sum = tot_sum[None, :] - tr_sum
        te_sumsq = tot_sumsq[None, :] - tr_sumsq

        tr_mean = tr_sum / n_half
        tr_var = np.maximum(0.0, (tr_sumsq - n_half * tr_mean * tr_mean) / max(n_half - 1, 1))
        tr_sd = np.sqrt(tr_var)
        tr_sr = np.full_like(tr_mean, -1e9)
        np.divide(tr_mean, tr_sd, out=tr_sr, where=tr_sd > 1e-12)

        te_mean = te_sum / n_half
        te_var = np.maximum(0.0, (te_sumsq - n_half * te_mean * te_mean) / max(n_half - 1, 1))
        te_sd = np.sqrt(te_var)
        te_sr = np.zeros_like(te_mean)
        np.divide(te_mean, te_sd, out=te_sr, where=te_sd > 1e-12)

        best_idx = np.argmax(tr_sr, axis=1)
        row_arange = np.arange(c_len)
        best_te_sr = te_sr[row_arange, best_idx]

        # Average rank strictly in (0, 1): 1 = worst, M = best
        less = np.sum(te_sr < best_te_sr[:, None] - 1e-12, axis=1)
        equal = np.sum(np.abs(te_sr - best_te_sr[:, None]) <= 1e-12, axis=1)
        avg_rank = less + 0.5 * (equal + 1.0)  # in [1, M]
        w_bar = avg_rank / (m + 1.0)           # in (0, 1), 0.5 = exact median

        oos_rank_pcts[start : start + c_len] = w_bar
        oos_sharpes[start : start + c_len] = best_te_sr

    pbo = float(np.mean(oos_rank_pcts <= 0.5))
    prob_loss = float(np.mean(oos_sharpes <= 0.0))
    return CSCVResult(
        pbo=round(pbo, 4),
        n_blocks=s,
        n_combinations=n_combos,
        n_variants=m,
        median_oos_rank_pct=round(float(np.median(oos_rank_pcts) * 100.0), 1),
        prob_oos_loss=round(prob_loss, 4),
    )


@dataclass(frozen=True)
class SPAResult:
    """Hansen (2005) SPA & White (2000) Reality Check via stationary block bootstrap."""

    spa_p_value: float        # Hansen SPA consistent p-value (lower = stronger edge)
    spa_beats_luck_pct: float # (1 - spa_p_value) * 100; require > 95%
    rc_p_value: float         # White's Reality Check p-value (more conservative)
    rc_beats_luck_pct: float  # (1 - rc_p_value) * 100
    best_variant: str         # Column name of best studentized variant
    observed_t_stat: float    # Max studentized mean statistic across variants
    n_bootstrap: int
    n_variants: int


def _newey_west_std(mat: np.ndarray, max_lag: int) -> np.ndarray:
    """Long-run Newey-West (Bartlett kernel) standard deviation for each column of T x M matrix."""
    t, m = mat.shape
    centered = mat - mat.mean(axis=0, keepdims=True)
    gamma0 = np.sum(centered * centered, axis=0) / max(t - 1, 1)
    lrv = gamma0.copy()
    for lag in range(1, min(max_lag, t - 1) + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        cov = np.sum(centered[lag:] * centered[:-lag], axis=0) / max(t - 1, 1)
        lrv += 2.0 * w * cov
    # Floor at 0.5 * sample variance so pathological negative HAC estimates stay stable
    lrv = np.maximum(lrv, 0.5 * gamma0)
    return np.sqrt(np.maximum(lrv, 0.0))


def _stationary_bootstrap_indices(
    t: int,
    n_bootstrap: int,
    avg_block_len: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Politis & Romano (1994) stationary block bootstrap index matrix of shape (n_bootstrap, t)."""
    p_new = min(1.0, max(1e-6, 1.0 / max(avg_block_len, 1.0)))
    starts = rng.integers(0, t, size=(n_bootstrap, t))
    new_block = rng.random(size=(n_bootstrap, t)) < p_new
    new_block[:, 0] = True
    idx = np.empty((n_bootstrap, t), dtype=np.int64)
    idx[:, 0] = starts[:, 0]
    for col in range(1, t):
        cont = (idx[:, col - 1] + 1) % t
        idx[:, col] = np.where(new_block[:, col], starts[:, col], cont)
    return idx


def hansen_spa_test(
    returns_matrix: pd.DataFrame,
    *,
    n_bootstrap: int = 1000,
    avg_block_len: float = 5.0,
    seed: int = 42,
) -> SPAResult:
    """Run Hansen's SPA and White's Reality Check on a T x M daily returns DataFrame.

    Preserves serial dependence via stationary block bootstrap and cross-variant correlation
    by resampling identical date indices across all M columns simultaneously.
    """
    clean = returns_matrix.dropna(how="all").fillna(0.0)
    mat = clean.to_numpy(dtype=np.float64)
    t, m = mat.shape
    if t < 20 or m < 1:
        raise VerifierError(f"SPA requires T>=20 and M>=1, got shape {(t, m)}")

    means = mat.mean(axis=0)
    max_lag = max(1, int(round(avg_block_len)))
    omega = _newey_west_std(mat, max_lag=max_lag)
    valid = omega > 1e-12
    t_stats = np.where(valid, math.sqrt(t) * means / np.where(valid, omega, 1.0), -1e9)
    best_i = int(np.argmax(t_stats))
    obs_t = float(max(0.0, t_stats[best_i]))

    # Re-centering: White RC subtracts full mean; Hansen SPA keeps clearly negative strategies below 0
    thresh = -math.sqrt(2.0 * math.log(max(math.log(max(t, 3)), 1.0001)))
    mu_spa = np.where(t_stats >= thresh, means, 0.0)
    mat_rc = mat - means[None, :]
    mat_spa = mat - mu_spa[None, :]

    rng = np.random.default_rng(seed)
    idx = _stationary_bootstrap_indices(t, n_bootstrap, avg_block_len, rng)

    spa_exceed = 0
    rc_exceed = 0
    inv_omega = np.where(valid, math.sqrt(t) / np.where(valid, omega, 1.0), 0.0)
    # Process in batches to keep memory small
    batch = 100
    for start in range(0, n_bootstrap, batch):
        sub_idx = idx[start : start + batch]  # (B, T)
        b_rc_means = mat_rc[sub_idx].mean(axis=1)   # (B, M)
        b_spa_means = mat_spa[sub_idx].mean(axis=1) # (B, M)
        t_rc = np.maximum(0.0, np.max(b_rc_means * inv_omega[None, :], axis=1))
        t_spa = np.maximum(0.0, np.max(b_spa_means * inv_omega[None, :], axis=1))
        rc_exceed += int(np.sum(t_rc >= obs_t))
        spa_exceed += int(np.sum(t_spa >= obs_t))

    p_spa = (spa_exceed + 1) / (n_bootstrap + 1)
    p_rc = (rc_exceed + 1) / (n_bootstrap + 1)
    return SPAResult(
        spa_p_value=round(float(p_spa), 4),
        spa_beats_luck_pct=round(float((1.0 - p_spa) * 100.0), 1),
        rc_p_value=round(float(p_rc), 4),
        rc_beats_luck_pct=round(float((1.0 - p_rc) * 100.0), 1),
        best_variant=str(clean.columns[best_i]),
        observed_t_stat=round(obs_t, 3),
        n_bootstrap=n_bootstrap,
        n_variants=m,
    )


def fold_sharpes(daily_returns: pd.Series, k: int = 5) -> list[float]:
    """Split daily returns into `k` consecutive chronological blocks and compute annualized Sharpe each."""
    r = daily_returns.dropna().to_numpy(dtype=float)
    if k <= 0 or len(r) < k * 2:
        return []
    out: list[float] = []
    for block in np.array_split(r, k):
        sd = float(block.std(ddof=1)) if len(block) > 1 else 0.0
        out.append(round(float(math.sqrt(252.0) * block.mean() / sd), 2) if sd > 0 else 0.0)
    return out


@dataclass(frozen=True)
class ExTopDaysResult:
    """Outlier-day concentration audit: what remains after dropping the K best trading days."""

    k_requested: int
    dropped: int
    active_days: int
    full_return_pct: float
    ex_return_pct: float
    ex_sharpe: float
    top_k_share_pct: float


def ex_top_days(daily_returns: pd.Series, *, k: int = 10) -> ExTopDaysResult | None:
    """Drop up to `k` best positive trading days to test if a handful of outliers carry the strategy."""
    r = daily_returns.dropna().astype(float)
    active_mask = r.abs() > 1e-12
    n_active = int(active_mask.sum())
    if n_active < 2 or k <= 0:
        return None
    pos_idx = r[r > 1e-12].sort_values(ascending=False).index
    drop_n = min(int(k), len(pos_idx), max(0, n_active - 1))
    drop_idx = pos_idx[:drop_n]
    r_ex = r.drop(index=drop_idx) if drop_n > 0 else r

    full_ret = float(np.prod(1.0 + np.clip(r.to_numpy(dtype=float), -0.999, None)) - 1.0) * 100.0
    ex_ret = float(np.prod(1.0 + np.clip(r_ex.to_numpy(dtype=float), -0.999, None)) - 1.0) * 100.0
    sd_ex = float(r_ex.std(ddof=1)) if len(r_ex) > 1 else 0.0
    ex_sr = float(math.sqrt(252.0) * r_ex.mean() / sd_ex) if sd_ex > 1e-12 else 0.0
    share = ((full_ret - ex_ret) / full_ret * 100.0) if full_ret > 1e-9 else 0.0
    return ExTopDaysResult(
        k_requested=int(k),
        dropped=drop_n,
        active_days=n_active,
        full_return_pct=round(full_ret, 2),
        ex_return_pct=round(ex_ret, 2),
        ex_sharpe=round(ex_sr, 2),
        top_k_share_pct=round(share, 1),
    )


def daily_clustered_t(
    trade_returns: Sequence[float],
    entry_dates: Sequence[str],
) -> tuple[float | None, int]:
    """Session-clustered trade t-statistic: multiple trades on the same calendar day count as one draw."""
    net = np.asarray([float(x) for x in trade_returns], dtype=np.float64)
    if len(net) < 2 or len(entry_dates) != len(net):
        return None, len(set(entry_dates))
    days = np.asarray(entry_dates)
    resid = pd.Series(net - net.mean()).groupby(days).sum().to_numpy(dtype=np.float64)
    k = len(resid)
    if k < 2 or not np.any(resid):
        return None, k
    se = math.sqrt(float(np.sum(resid * resid)) * k / (k - 1)) / len(net)
    if se <= 1e-15:
        return None, k
    return round(float(net.mean() / se), 3), k


def years_to_significance(daily_returns: pd.Series, *, target_t: float = 2.0) -> float | None:
    """Estimated forward trading years needed to reach `t >= target_t` at observed daily mean/SD."""
    sr_d = daily_sharpe(daily_returns)
    if sr_d is None or sr_d <= 1e-9 or target_t <= 0:
        return None
    return round(float((target_t / sr_d) ** 2 / 252.0), 2)


def forward_stretch_percentile(
    backtest_trade_returns: Sequence[float],
    forward_trade_returns: Sequence[float],
) -> float | None:
    """Share [0..100] of contiguous backtest windows of length len(forward) that did worse than forward."""
    bt = np.asarray([float(x) for x in backtest_trade_returns if math.isfinite(float(x))], dtype=np.float64)
    fwd = np.asarray([float(x) for x in forward_trade_returns if math.isfinite(float(x))], dtype=np.float64)
    m = len(fwd)
    if m < 1 or len(bt) < m:
        return None
    fwd_ret = float(np.prod(np.clip(1.0 + fwd, 1e-3, None)) - 1.0)
    log_bt = np.log(np.clip(1.0 + bt, 1e-3, None))
    csum = np.concatenate(([0.0], np.cumsum(log_bt)))
    win_rets = np.expm1(csum[m:] - csum[:-m])
    return round(float(np.mean(win_rets < fwd_ret) * 100.0), 1)


@dataclass(frozen=True)
class RandomEntryResult:
    """Matched time-of-day / same-year random-entry timing control (Strategy Ledger check_trades)."""

    real_mean_pct: float
    random_mean_pct: float
    beats_pct: float
    p_value: float
    trades_used: int
    n_draws: int


def random_entry_control(
    bars: pd.DataFrame,
    target: pd.Series,
    *,
    signed: bool = False,
    short_bars: pd.DataFrame | None = None,
    n_draws: int = 500,
    seed: int = 42,
) -> RandomEntryResult:
    """Compare real trade entries against random days at the same time of day, year, side, and hold length.

    Isolates WHEN the strategy trades from market drift and time-of-day seasonality. Both real and random
    trades are priced at next-bar opens before costs so differences reflect entry timing, not fill models.
    """
    if n_draws <= 0 or len(bars) < 4:
        return RandomEntryResult(0.0, 0.0, 0.0, 1.0, 0, max(0, int(n_draws)))

    use_pair = signed and short_bars is not None
    if use_pair:
        assert short_bars is not None
        common = bars.index.intersection(short_bars.index)
        bars = bars.loc[common]
        short_bars = short_bars.loc[common]

    n = len(bars)
    t_arr = target.reindex(bars.index).fillna(0.0).to_numpy(dtype=float)
    held = np.empty(n, dtype=float)
    held[0] = 0.0
    held[1:] = np.clip(t_arr[:-1], -1.0, 1.0) if signed else np.clip(t_arr[:-1], 0.0, 1.0)
    sides = np.sign(held)

    # Extract contiguous non-zero position runs: (entry_bar_idx, hold_bars, side)
    trades: list[tuple[int, int, float]] = []
    i = 0
    while i < n:
        s = float(sides[i])
        if s == 0.0:
            i += 1
            continue
        j = i + 1
        while j < n and float(sides[j]) == s:
            j += 1
        hold = j - i
        if i + hold < n:
            trades.append((i, hold, s))
        i = j

    if len(trades) < 2:
        return RandomEntryResult(0.0, 0.0, 0.0, 1.0, len(trades), int(n_draws))

    long_open = bars["Open"].to_numpy(dtype=float)
    short_open = short_bars["Open"].to_numpy(dtype=float) if (use_pair and short_bars is not None) else None

    def _ret_pct(starts: np.ndarray, hold: int, side: float) -> np.ndarray:
        if side < 0 and short_open is not None:
            return (short_open[starts + hold] / short_open[starts] - 1.0) * 100.0
        move = long_open[starts + hold] / long_open[starts] - 1.0
        return (move if side > 0 else -move) * 100.0

    idx_dt = pd.DatetimeIndex(bars.index)
    years = idx_dt.year.to_numpy()
    minutes = (idx_dt.hour * 60 + idx_dt.minute).to_numpy()
    days = idx_dt.normalize().to_numpy()

    by_ym = pd.Series(np.arange(n)).groupby([years, minutes]).indices
    by_m = pd.Series(np.arange(n)).groupby(minutes).indices

    rng = np.random.default_rng(seed)
    real_sum = 0.0
    rand_totals = np.zeros(n_draws, dtype=np.float64)
    for a, h, s in trades:
        real_sum += float(_ret_pct(np.array([a]), h, s)[0])
        pool = by_ym[(years[a], minutes[a])]
        pool = pool[(pool + h < n) & (days[pool] != days[a])]
        if len(pool) < 5:
            pool = by_m[minutes[a]]
            pool = pool[(pool + h < n) & (days[pool] != days[a])]
        if len(pool) < 5:
            pool = np.arange(n - h)
            pool = pool[days[pool] != days[a]]
        if len(pool) == 0:
            pool = np.arange(n - h)
        picks = rng.choice(pool, size=n_draws)
        rand_totals += _ret_pct(picks, h, s)

    m_tr = len(trades)
    real_mean = real_sum / m_tr
    rand_means = rand_totals / m_tr
    beats = float(np.mean(rand_means < real_mean) * 100.0)
    p_val = float((int(np.sum(rand_means >= real_mean)) + 1) / (n_draws + 1))
    return RandomEntryResult(
        real_mean_pct=round(real_mean, 4),
        random_mean_pct=round(float(rand_means.mean()), 4),
        beats_pct=round(beats, 1),
        p_value=round(p_val, 4),
        trades_used=m_tr,
        n_draws=int(n_draws),
    )


@dataclass(frozen=True)
class PermutationResult:
    p_value: float
    real_sharpe: float
    mean_perm_sharpe: float
    exceedances: int
    n_permutations: int


def permute_bars(bars: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Monte Carlo bar permutation in log-price space (Timothy Masters MCPT).

    Preserves start Open, end Close (exact Buy & Hold return), intra-bar OHLC geometry
    (Low <= Open, Close <= High), volume coupling, and separate overnight vs intraday gap pools,
    while destroying serial patterns.
    """
    n = len(bars)
    if n < 3:
        return bars.copy()

    log_o = np.log(bars["Open"].to_numpy(dtype=float))
    log_h = np.log(bars["High"].to_numpy(dtype=float))
    log_l = np.log(bars["Low"].to_numpy(dtype=float))
    log_c = np.log(bars["Close"].to_numpy(dtype=float))
    vol = bars["Volume"].to_numpy()

    # Relative intra-bar geometry + inter-bar gaps
    r_h = log_h - log_o
    r_l = log_l - log_o
    r_c = log_c - log_o
    r_gap = log_o[1:] - log_c[:-1]

    # Shuffle intra-bar shapes (coupled with Volume) across all bars
    bar_perm = rng.permutation(n)
    r_h_p = r_h[bar_perm]
    r_l_p = r_l[bar_perm]
    r_c_p = r_c[bar_perm]
    vol_p = vol[bar_perm]

    # Shuffle overnight gaps and intraday gaps independently so session-open jumps stay at opens
    r_gap_p = r_gap.copy()
    dates = bars.index.normalize()
    is_overnight = np.asarray(dates[1:] != dates[:-1], dtype=bool)
    for mask in (is_overnight, ~is_overnight):
        idx = np.flatnonzero(mask)
        if len(idx) > 1:
            r_gap_p[idx] = r_gap[rng.permutation(idx)]

    # Vectorized reconstruction in log space
    new_log_o = np.empty(n, dtype=float)
    new_log_o[0] = log_o[0]
    new_log_o[1:] = log_o[0] + np.cumsum(r_c_p[:-1] + r_gap_p)

    out = pd.DataFrame(
        {
            "Open": np.exp(new_log_o),
            "High": np.exp(new_log_o + r_h_p),
            "Low": np.exp(new_log_o + r_l_p),
            "Close": np.exp(new_log_o + r_c_p),
            "Volume": vol_p,
        },
        index=bars.index,
    )
    out.attrs.update(bars.attrs)
    return out


def _fast_sharpe(
    bars: pd.DataFrame,
    target: pd.Series,
    cost_bps: float,
    *,
    signed: bool = False,
) -> float:
    """Vectorized next-bar-open annualized daily Sharpe used identically on real & permuted bars."""
    n = len(bars)
    if n < 3:
        return 0.0
    t_arr = target.reindex(bars.index).fillna(0.0).to_numpy(dtype=float)
    pos = np.empty(n, dtype=float)
    pos[0] = 0.0
    pos[1:] = np.clip(t_arr[:-1], -0.99, 0.99) if signed else np.clip(t_arr[:-1], 0.0, 0.99)

    opens = bars["Open"].to_numpy(dtype=float)
    closes = bars["Close"].to_numpy(dtype=float)
    bar_price_ret = np.empty(n, dtype=float)
    bar_price_ret[:-1] = opens[1:] / opens[:-1] - 1.0
    bar_price_ret[-1] = closes[-1] / opens[-1] - 1.0

    turnover = np.abs(np.diff(pos, prepend=0.0))
    turnover[-1] += abs(pos[-1])
    strat_ret = pos * bar_price_ret - turnover * (cost_bps / 10_000.0)
    equity = np.cumprod(1.0 + np.clip(strat_ret, -0.999, None))

    dates = bars.index.normalize()
    if len(dates.unique()) == n:
        eq_daily = pd.Series(equity, index=dates)
    else:
        eq_daily = pd.Series(equity, index=bars.index).groupby(dates).last()
    daily = eq_daily.pct_change().dropna()
    if len(daily) < 2:
        return 0.0
    sd = float(daily.std(ddof=1))
    return float(math.sqrt(252.0) * daily.mean() / sd) if sd > 0 else 0.0


def permute_pair_bars(
    long_bars: pd.DataFrame,
    short_bars: pd.DataFrame,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Permute aligned long/inverse pair bars using identical indices to preserve inverse correlation."""
    n = len(long_bars)
    if n < 3:
        return long_bars.copy(), short_bars.copy()

    bar_perm = rng.permutation(n)
    dates = long_bars.index.normalize()
    is_overnight = np.asarray(dates[1:] != dates[:-1], dtype=bool)
    gap_perm = np.arange(n - 1)
    for mask in (is_overnight, ~is_overnight):
        idx = np.flatnonzero(mask)
        if len(idx) > 1:
            gap_perm[idx] = rng.permutation(idx)

    def _rebuild(bars: pd.DataFrame) -> pd.DataFrame:
        log_o = np.log(bars["Open"].to_numpy(dtype=float))
        log_h = np.log(bars["High"].to_numpy(dtype=float))
        log_l = np.log(bars["Low"].to_numpy(dtype=float))
        log_c = np.log(bars["Close"].to_numpy(dtype=float))
        vol = bars["Volume"].to_numpy()

        r_h_p = (log_h - log_o)[bar_perm]
        r_l_p = (log_l - log_o)[bar_perm]
        r_c_p = (log_c - log_o)[bar_perm]
        r_gap_p = (log_o[1:] - log_c[:-1])[gap_perm]
        vol_p = vol[bar_perm]

        new_log_o = np.empty(n, dtype=float)
        new_log_o[0] = log_o[0]
        new_log_o[1:] = log_o[0] + np.cumsum(r_c_p[:-1] + r_gap_p)

        out = pd.DataFrame(
            {
                "Open": np.exp(new_log_o),
                "High": np.exp(new_log_o + r_h_p),
                "Low": np.exp(new_log_o + r_l_p),
                "Close": np.exp(new_log_o + r_c_p),
                "Volume": vol_p,
            },
            index=bars.index,
        )
        out.attrs.update(bars.attrs)
        return out

    return _rebuild(long_bars), _rebuild(short_bars)


def _fast_pair_sharpe(
    long_bars: pd.DataFrame,
    short_bars: pd.DataFrame,
    target: pd.Series,
    cost_bps: float,
) -> float:
    """Vectorized next-bar-open annualized daily Sharpe for a signed long/inverse pair."""
    n = len(long_bars)
    if n < 3:
        return 0.0
    t_arr = target.reindex(long_bars.index).fillna(0.0).to_numpy(dtype=float)
    held = np.empty(n, dtype=float)
    held[0] = 0.0
    held[1:] = t_arr[:-1]
    long_w = np.clip(held, 0.0, None)
    short_w = np.clip(-held, 0.0, None)

    def _o2o(bars: pd.DataFrame) -> np.ndarray:
        opens = bars["Open"].to_numpy(dtype=float)
        closes = bars["Close"].to_numpy(dtype=float)
        ret = np.empty(n, dtype=float)
        ret[:-1] = opens[1:] / opens[:-1] - 1.0
        ret[-1] = closes[-1] / opens[-1] - 1.0
        return ret

    gross = long_w * _o2o(long_bars) + short_w * _o2o(short_bars)
    turnover = np.abs(np.diff(long_w, prepend=0.0)) + np.abs(np.diff(short_w, prepend=0.0))
    net = gross - turnover * (cost_bps / 10_000.0)
    equity = np.cumprod(1.0 + np.clip(net, -0.999, None))

    dates = long_bars.index.normalize()
    if len(dates.unique()) == n:
        eq_daily = pd.Series(equity, index=dates)
    else:
        eq_daily = pd.Series(equity, index=long_bars.index).groupby(dates).last()
    daily = eq_daily.pct_change().dropna()
    if len(daily) < 2:
        return 0.0
    sd = float(daily.std(ddof=1))
    return float(math.sqrt(252.0) * daily.mean() / sd) if sd > 0 else 0.0


def mcpt_test(
    spec: StrategySpec,
    bars: pd.DataFrame,
    *,
    cost_bps: float = DEFAULT_COST_BPS,
    n_permutations: int = 200,
    seed: int = 42,
    real_target: pd.Series | None = None,
    short_bars: pd.DataFrame | None = None,
) -> PermutationResult:
    """Run Monte Carlo Permutation Test on `bars` to separate timing alpha from market drift/noise."""
    if n_permutations <= 0:
        raise ValueError(f"n_permutations must be > 0, got {n_permutations}")
    use_pair = spec.signed and short_bars is not None
    if use_pair:
        assert short_bars is not None
        common = bars.index.intersection(short_bars.index)
        bars = bars.loc[common]
        short_bars = short_bars.loc[common]
        target = target_positions(spec, bars) if real_target is None else real_target.reindex(common).fillna(0.0)
        real_sr = _fast_pair_sharpe(bars, short_bars, target, cost_bps)
    else:
        target = target_positions(spec, bars) if real_target is None else real_target
        real_sr = _fast_sharpe(bars, target, cost_bps, signed=spec.signed)

    rng = np.random.default_rng(seed)
    perm_srs = np.empty(n_permutations, dtype=float)
    for i in range(n_permutations):
        if use_pair:
            assert short_bars is not None
            plong, pshort = permute_pair_bars(bars, short_bars, rng)
            ptarget = target_positions(spec, plong)
            perm_srs[i] = _fast_pair_sharpe(plong, pshort, ptarget, cost_bps)
        else:
            pbars = permute_bars(bars, rng)
            ptarget = target_positions(spec, pbars)
            perm_srs[i] = _fast_sharpe(pbars, ptarget, cost_bps, signed=spec.signed)

    exceedances = int(np.sum(perm_srs >= real_sr))
    p_value = (exceedances + 1) / (n_permutations + 1)
    return PermutationResult(
        p_value=round(float(p_value), 4),
        real_sharpe=round(real_sr, 3),
        mean_perm_sharpe=round(float(perm_srs.mean()), 3),
        exceedances=exceedances,
        n_permutations=n_permutations,
    )


class TrialLedger:
    """Append-only JSONL record of every verified strategy trial."""

    def __init__(self, path: Path = TRIAL_LEDGER_PATH) -> None:
        self.path = path

    def records(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        rows: list[dict[str, Any]] = []
        for line in self.path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return rows

    def append(self, record: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        entry = {"ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), **record}
        with self.path.open("a") as fh:
            fh.write(json.dumps(entry, default=str) + "\n")

    def record_trial(
        self,
        *,
        kind: str,
        strategy: str,
        symbol: str,
        cost_bps: float,
        dev_result: BacktestResult,
        holdout_result: BacktestResult | None = None,
        spec_hash: str = "",
        idea_id: str = "",
        short_symbol: str = "",
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append a standardized trial record for backtest, compare, pair, or verify runs."""
        sr = daily_sharpe(dev_result.daily_returns)
        rec: dict[str, Any] = {
            "kind": kind,
            "strategy": strategy,
            "symbol": symbol.upper(),
            "spec_hash": spec_hash,
            "cost_bps": cost_bps,
            "dev": _result_summary(dev_result),
            "dev_sr_daily": round(sr, 6) if sr is not None else None,
            "holdout": _result_summary(holdout_result) if holdout_result is not None else None,
        }
        if short_symbol:
            rec["short_symbol"] = short_symbol.upper()
        if idea_id:
            rec["idea_id"] = idea_id
        if extra:
            rec.update(extra)
        self.append(rec)
        return rec

    def trial_count(
        self,
        rules: dict[str, Any],
        ideas_path: Path = IDEAS_FILE,
    ) -> dict[str, int]:
        recs = self.records()
        n_ledger = sum(1 for r in recs if "dev" in r)
        ledger_idea_ids = {str(r["idea_id"]) for r in recs if r.get("idea_id")}
        n_ideas = 0
        if ideas_path.exists():
            try:
                n_ideas = sum(
                    1
                    for idea in load_ideas(ideas_path)
                    if idea.status in TESTED_IDEA_STATUSES and idea.id not in ledger_idea_ids
                )
            except Exception:
                n_ideas = 0
        ext = int(rules.get("external_trials", 0))
        return {
            "ledger": n_ledger,
            "ideas": n_ideas,
            "external": ext,
            "total": n_ledger + n_ideas + ext,
        }

    def holdout_touches(
        self,
        now: dt.datetime | None = None,
        days: int = 30,
    ) -> tuple[int, int]:
        """Return (touches in rolling `days`, touches ever). Only locked `verify` touches count."""
        now = now or dt.datetime.now(dt.timezone.utc)
        stamps: list[dt.datetime] = []
        for rec in self.records():
            if rec.get("holdout") is None or rec.get("kind", "verify") != "verify":
                continue
            try:
                ts = dt.datetime.fromisoformat(rec["ts"])
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=dt.timezone.utc)
                stamps.append(ts)
            except Exception:
                continue
        recent = sum(1 for ts in stamps if now - ts <= dt.timedelta(days=days))
        return recent, len(stamps)

    def sr_variance(self, extra_daily_srs: Sequence[float], t: int) -> float:
        """Variance of per-day dev Sharpes across logged trials, floored at null 1/T."""
        srs = [float(r["dev_sr_daily"]) for r in self.records() if r.get("dev_sr_daily") is not None]
        srs.extend(float(x) for x in extra_daily_srs if x is not None)
        var = float(np.var(srs)) if len(srs) > 1 else 0.0
        return max(var, 1.0 / max(t, 2))


def _result_summary(r: BacktestResult) -> dict[str, Any]:
    return {
        "start": str(r.start.date()),
        "end": str(r.end.date()),
        "bars": r.bars,
        "return_pct": round(r.return_pct, 2),
        "buy_hold_pct": round(r.buy_hold_pct, 2),
        "sharpe": round(r.sharpe, 2),
        "max_drawdown_pct": round(r.max_drawdown_pct, 2),
        "trades": r.trades,
        "win_rate_pct": round(r.win_rate_pct, 1),
        "profit_factor": round(r.profit_factor, 2),
        "expectancy_pct": round(r.expectancy_pct, 3),
        "worst_trade_pct": round(r.worst_trade_pct, 2),
        "worst_day_pct": round(r.worst_day_pct, 2),
        "gap_filtered_trades": r.gap_filtered_trades,
    }


@dataclass(frozen=True)
class VerificationReport:
    strategy: str
    symbol: str
    holdout_start: str
    dev: BacktestResult
    dev_passed: bool
    dev_fails: tuple[str, ...]
    folds_sharpe: tuple[float, ...]
    dsr_dev: float
    n_trials: int
    cost_stress: BacktestResult | None
    neighbours_tested: int
    neighbours_positive: int
    mcpt: PermutationResult | None
    holdout: BacktestResult | None
    holdout_passed: bool | None
    holdout_fails: tuple[str, ...]
    dsr_holdout: float | None
    holdout_touches_30d: int
    holdout_touches_ever: int
    rules_fingerprint: str
    record: dict[str, Any]
    mc_dd: MonteCarloDDResult | None = None
    pool_cscv: CSCVResult | None = None
    pool_spa: SPAResult | None = None
    ex_top_days: ExTopDaysResult | None = None
    delay_stress: BacktestResult | None = None
    random_entry: RandomEntryResult | None = None
    daily_t: float | None = None
    distinct_entry_days: int = 0
    years_to_t2: float | None = None


def verify_strategy(
    spec: StrategySpec,
    bars: pd.DataFrame,
    rules: dict[str, Any],
    ledger: TrialLedger,
    *,
    symbol: str,
    cash: float = DEFAULT_CASH,
    cost_bps: float = DEFAULT_COST_BPS,
    ideas_path: Path = IDEAS_FILE,
    neighbour_specs: Sequence[StrategySpec] = (),
    check_holdout: bool = False,
    record: bool = True,
    rules_path: Path = VERIFIER_RULES_PATH,
    short_bars: pd.DataFrame | None = None,
    short_symbol: str = "",
    idea_id: str = "",
) -> VerificationReport:
    """Run two-stage verification: dev first (always), locked holdout only if dev passes + requested."""
    use_pair = spec.signed
    if use_pair:
        if short_bars is None:
            raise VerifierError(f"{spec.name} is a signed pair strategy; pass --short-symbol <inverse_etf>")
        common = bars.index.intersection(short_bars.index)
        if len(common) < 2:
            raise VerifierError(f"{spec.name}: long and inverse bars do not overlap")
        bars = bars.loc[common]
        short_bars = short_bars.loc[common]

    dev_bars, hold_bars = split_locked(bars, rules["holdout_start"])
    dev_short = short_bars.loc[dev_bars.index] if (use_pair and short_bars is not None) else None
    hold_short = short_bars.loc[hold_bars.index] if (use_pair and short_bars is not None) else None

    full_target = target_positions(spec, bars)
    dev_target = full_target.loc[dev_bars.index]
    hold_target = full_target.loc[hold_bars.index]
    if use_pair:
        assert dev_short is not None
        dev_res = run_pair_backtest(spec, dev_bars, dev_short, cash=cash, cost_bps=cost_bps, target=dev_target)
    else:
        dev_res = run_backtest(spec, dev_bars, cash=cash, cost_bps=cost_bps, target=dev_target)

    counts = ledger.trial_count(rules, ideas_path=ideas_path)
    n_trials = counts["total"] + 1  # include this trial
    dev_sr = daily_sharpe(dev_res.daily_returns)
    sr_var = ledger.sr_variance([dev_sr] if dev_sr is not None else [], len(dev_res.daily_returns))
    dsr_dev = deflated_sharpe(dev_res.daily_returns, n_trials=n_trials, sr_trials_var=sr_var)

    dev_rules = rules["dev"]
    folds = fold_sharpes(dev_res.daily_returns, int(dev_rules["folds"]))
    pos_folds = sum(1 for s in folds if s > 0)

    dev_fails: list[str] = []
    if dev_res.return_pct <= 0:
        dev_fails.append(f"dev return {dev_res.return_pct:.2f}% <= 0")
    if dev_res.trades < int(dev_rules["min_trades"]):
        dev_fails.append(f"dev trades {dev_res.trades} < {dev_rules['min_trades']}")
    if dev_res.sharpe < float(dev_rules["min_sharpe"]):
        dev_fails.append(f"dev Sharpe {dev_res.sharpe:.2f} < {dev_rules['min_sharpe']}")
    if len(folds) < int(dev_rules["folds"]) or pos_folds < int(dev_rules["min_positive_folds"]):
        dev_fails.append(f"positive in {pos_folds}/{len(folds)} dev folds < {dev_rules['min_positive_folds']}")
    if dsr_dev < float(dev_rules["min_deflated_sharpe"]):
        dev_fails.append(
            f"dev DSR {dsr_dev:.3f} < {dev_rules['min_deflated_sharpe']} ({n_trials} total trials)"
        )

    cost_stress: BacktestResult | None = None
    delay_stress: BacktestResult | None = None
    rand_entry_res: RandomEntryResult | None = None
    nb_tested = 0
    nb_positive = 0
    mcpt_res: PermutationResult | None = None

    ex_k = int(dev_rules.get("ex_top_days_k", 10))
    ex_top_res = ex_top_days(dev_res.daily_returns, k=ex_k)
    dev_daily_t, distinct_days = daily_clustered_t(dev_res.trade_returns, dev_res.entry_dates)
    yrs_t2 = years_to_significance(dev_res.daily_returns, target_t=2.0)

    if not dev_fails:
        stress_mult = float(dev_rules["cost_stress_mult"])
        if use_pair:
            assert dev_short is not None
            cost_stress = run_pair_backtest(
                spec, dev_bars, dev_short, cash=cash, cost_bps=cost_bps * stress_mult, target=dev_target
            )
        else:
            cost_stress = run_backtest(spec, dev_bars, cash=cash, cost_bps=cost_bps * stress_mult, target=dev_target)
        if cost_stress.return_pct <= 0 or cost_stress.sharpe <= 0:
            dev_fails.append(
                f"fails {stress_mult:g}x cost stress ({cost_bps * stress_mult:g} bps): "
                f"ret {cost_stress.return_pct:.2f}%, Sharpe {cost_stress.sharpe:.2f}"
            )
        if (
            bool(dev_rules.get("require_ex_top_days_positive", False))
            and ex_top_res is not None
            and ex_top_res.active_days >= max(20, ex_top_res.dropped + 5)
            and ex_top_res.ex_return_pct <= 0
        ):
            dev_fails.append(
                f"fails ex-top-{ex_top_res.dropped}-days check: ret {ex_top_res.ex_return_pct:+.2f}% <= 0 "
                f"(top {ex_top_res.dropped} days = {ex_top_res.top_k_share_pct:.0f}% of profit)"
            )
        delay_target = dev_target.shift(1).fillna(0.0)
        if use_pair:
            assert dev_short is not None
            delay_stress = run_pair_backtest(
                spec, dev_bars, dev_short, cash=cash, cost_bps=cost_bps, target=delay_target
            )
        else:
            delay_stress = run_backtest(spec, dev_bars, cash=cash, cost_bps=cost_bps, target=delay_target)
        if bool(dev_rules.get("require_delay_positive", False)) and (
            delay_stress.return_pct <= 0 or delay_stress.sharpe <= 0
        ):
            dev_fails.append(
                f"fails 1-bar delay stress: ret {delay_stress.return_pct:+.2f}%, Sharpe {delay_stress.sharpe:.2f}"
            )
        rand_draws = int(dev_rules.get("random_entry_draws", 0))
        if rand_draws > 0:
            rand_entry_res = random_entry_control(
                dev_bars,
                dev_target,
                signed=spec.signed,
                short_bars=dev_short,
                n_draws=rand_draws,
            )
            min_beats = float(dev_rules.get("random_entry_min_beats", 0.95)) * 100.0
            if rand_entry_res.trades_used >= 5 and rand_entry_res.beats_pct < min_beats:
                dev_fails.append(
                    f"random-entry control beats {rand_entry_res.beats_pct:.1f}% < {min_beats:.0f}% "
                    f"(real {rand_entry_res.real_mean_pct:+.3f}% vs rand {rand_entry_res.random_mean_pct:+.3f}%, "
                    f"p={rand_entry_res.p_value:.3f})"
                )
        if neighbour_specs:
            nb_tested = len(neighbour_specs)
            for nspec in neighbour_specs:
                if use_pair and nspec.signed:
                    assert dev_short is not None
                    nres = run_pair_backtest(nspec, dev_bars, dev_short, cash=cash, cost_bps=cost_bps)
                else:
                    nres = run_backtest(nspec, dev_bars, cash=cash, cost_bps=cost_bps)
                if nres.sharpe > 0 and nres.return_pct > 0:
                    nb_positive += 1
            share = nb_positive / nb_tested
            if share < float(dev_rules["min_neighbour_share"]):
                dev_fails.append(
                    f"neighbour stability {nb_positive}/{nb_tested} ({share:.0%}) < {dev_rules['min_neighbour_share']:.0%}"
                )
        n_perms = int(dev_rules["mcpt_permutations"])
        if n_perms > 0:
            mcpt_res = mcpt_test(
                spec,
                dev_bars,
                cost_bps=cost_bps,
                n_permutations=n_perms,
                real_target=dev_target,
                short_bars=dev_short,
            )
            max_p = float(dev_rules["mcpt_max_pvalue"])
            if mcpt_res.p_value > max_p:
                dev_fails.append(
                    f"MCPT p={mcpt_res.p_value:.3f} > {max_p} "
                    f"({mcpt_res.exceedances}/{mcpt_res.n_permutations} perm Sharpe >= {mcpt_res.real_sharpe:.2f}, "
                    f"mean perm {mcpt_res.mean_perm_sharpe:.2f})"
                )

    dev_passed = not dev_fails

    touches_30d, touches_ever = ledger.holdout_touches()
    hold_res: BacktestResult | None = None
    hold_passed: bool | None = None
    hold_fails: list[str] = []
    dsr_hold: float | None = None

    if check_holdout:
        if not dev_passed:
            hold_passed = False
            hold_fails.append("skipped holdout: dev gates did not pass")
        elif touches_30d >= int(rules["holdout_touches_per_30d"]):
            hold_passed = False
            hold_fails.append(
                f"holdout budget exhausted ({touches_30d}/{rules['holdout_touches_per_30d']} touches in last 30d)"
            )
        else:
            if use_pair:
                assert hold_short is not None
                hold_res = run_pair_backtest(
                    spec, hold_bars, hold_short, cash=cash, cost_bps=cost_bps, target=hold_target
                )
            else:
                hold_res = run_backtest(spec, hold_bars, cash=cash, cost_bps=cost_bps, target=hold_target)
            touches_30d += 1
            touches_ever += 1
            dsr_hold = deflated_sharpe(hold_res.daily_returns, n_trials=max(1, touches_ever), sr_trials_var=None)
            h_rules = rules["holdout"]
            if hold_res.return_pct <= 0:
                hold_fails.append(f"holdout return {hold_res.return_pct:.2f}% <= 0")
            if hold_res.trades < int(h_rules["min_trades"]):
                hold_fails.append(f"holdout trades {hold_res.trades} < {h_rules['min_trades']}")
            if hold_res.sharpe < float(h_rules["min_sharpe"]):
                hold_fails.append(f"holdout Sharpe {hold_res.sharpe:.2f} < {h_rules['min_sharpe']}")
            if hold_res.profit_factor < float(h_rules["min_profit_factor"]):
                hold_fails.append(f"holdout PF {hold_res.profit_factor:.2f} < {h_rules['min_profit_factor']}")
            if hold_res.expectancy_pct <= 0:
                hold_fails.append(f"holdout expectancy {hold_res.expectancy_pct:.3f}% <= 0")
            if dsr_hold < float(h_rules["min_deflated_sharpe"]):
                hold_fails.append(
                    f"holdout DSR {dsr_hold:.3f} < {h_rules['min_deflated_sharpe']} ({touches_ever} holdout touches)"
                )
            if hold_res.worst_day_pct < float(h_rules["worst_day_pct"]):
                hold_fails.append(
                    f"holdout worst day {hold_res.worst_day_pct:.2f}% < {h_rules['worst_day_pct']}%"
                )
            hold_passed = not hold_fails

    mc_dd_res: MonteCarloDDResult | None = (
        monte_carlo_trade_dd(dev_res.trade_returns) if len(dev_res.trade_returns) >= 5 else None
    )

    fp = rules_fingerprint(rules_path)
    rec: dict[str, Any] = {
        "kind": "verify",
        "strategy": spec.name,
        "symbol": symbol.upper(),
        "short_symbol": short_symbol.upper() if short_symbol else None,
        "spec_hash": strategy_fingerprint(spec),
        "idea_id": idea_id or None,
        "cost_bps": cost_bps,
        "holdout_start": str(rules["holdout_start"]),
        "rules_fingerprint": fp,
        "n_trials": n_trials,
        "dev": _result_summary(dev_res),
        "dev_sr_daily": round(dev_sr, 6) if dev_sr is not None else None,
        "folds_sharpe": folds,
        "dsr_dev": round(dsr_dev, 4),
        "cost_stress_return_pct": round(cost_stress.return_pct, 2) if cost_stress is not None else None,
        "delay_stress_return_pct": round(delay_stress.return_pct, 2) if delay_stress is not None else None,
        "daily_t": dev_daily_t,
        "distinct_entry_days": distinct_days,
        "years_to_t2": yrs_t2,
        "ex_top_days": (
            {
                "dropped": ex_top_res.dropped,
                "active_days": ex_top_res.active_days,
                "ex_return_pct": ex_top_res.ex_return_pct,
                "ex_sharpe": ex_top_res.ex_sharpe,
                "top_k_share_pct": ex_top_res.top_k_share_pct,
            }
            if ex_top_res is not None
            else None
        ),
        "random_entry": (
            {
                "real_mean_pct": rand_entry_res.real_mean_pct,
                "random_mean_pct": rand_entry_res.random_mean_pct,
                "beats_pct": rand_entry_res.beats_pct,
                "p_value": rand_entry_res.p_value,
                "trades_used": rand_entry_res.trades_used,
                "n_draws": rand_entry_res.n_draws,
            }
            if rand_entry_res is not None
            else None
        ),
        "neighbours": {"tested": nb_tested, "positive": nb_positive} if nb_tested else None,
        "mcpt": (
            {
                "p_value": mcpt_res.p_value,
                "real_sharpe": mcpt_res.real_sharpe,
                "mean_perm_sharpe": mcpt_res.mean_perm_sharpe,
                "exceedances": mcpt_res.exceedances,
                "n_permutations": mcpt_res.n_permutations,
            }
            if mcpt_res is not None
            else None
        ),
        "mc_dd": (
            {
                "n_trades": mc_dd_res.n_trades,
                "n_sims": mc_dd_res.n_sims,
                "real_max_dd_pct": mc_dd_res.real_max_dd_pct,
                "median_dd_pct": mc_dd_res.median_dd_pct,
                "p95_dd_pct": mc_dd_res.p95_dd_pct,
                "p99_dd_pct": mc_dd_res.p99_dd_pct,
                "dd_ratio_p95": mc_dd_res.dd_ratio_p95,
            }
            if mc_dd_res is not None
            else None
        ),
        "dev_passed": dev_passed,
        "dev_fails": dev_fails,
        "holdout": _result_summary(hold_res) if hold_res is not None else None,
        "dsr_holdout": round(dsr_hold, 4) if dsr_hold is not None else None,
        "holdout_passed": hold_passed,
        "holdout_fails": hold_fails,
    }
    if record:
        ledger.append(rec)

    return VerificationReport(
        strategy=spec.name,
        symbol=symbol.upper(),
        holdout_start=str(rules["holdout_start"]),
        dev=dev_res,
        dev_passed=dev_passed,
        dev_fails=tuple(dev_fails),
        folds_sharpe=tuple(folds),
        dsr_dev=round(dsr_dev, 4),
        n_trials=n_trials,
        cost_stress=cost_stress,
        neighbours_tested=nb_tested,
        neighbours_positive=nb_positive,
        mcpt=mcpt_res,
        holdout=hold_res,
        holdout_passed=hold_passed,
        holdout_fails=tuple(hold_fails),
        dsr_holdout=round(dsr_hold, 4) if dsr_hold is not None else None,
        holdout_touches_30d=touches_30d,
        holdout_touches_ever=touches_ever,
        rules_fingerprint=fp,
        record=rec,
        mc_dd=mc_dd_res,
        ex_top_days=ex_top_res,
        delay_stress=delay_stress,
        random_entry=rand_entry_res,
        daily_t=dev_daily_t,
        distinct_entry_days=distinct_days,
        years_to_t2=yrs_t2,
    )


def coach_view(record: dict[str, Any]) -> dict[str, Any]:
    """Strip holdout metrics so an automated research agent can never overfit the locked holdout."""
    view = {k: record[k] for k in COACH_KEYS if k in record}
    view["went_to_holdout"] = record.get("holdout") is not None
    return json.loads(json.dumps(view, default=str))


def render_verification(rep: VerificationReport) -> str:
    d = rep.dev
    t_dev = max(len(d.daily_returns.dropna()), 2)
    luck_sr = expected_max_sharpe(rep.n_trials, 1.0 / t_dev, annualize=True)
    short_sym = rep.record.get("short_symbol")
    sym_label = f"{rep.symbol}/{short_sym}" if short_sym else rep.symbol
    gap_str = f" | gap-filtered {d.gap_filtered_trades}" if d.gap_filtered_trades else ""
    lines = [
        f"Verify {rep.strategy} on {sym_label} | holdout_start={rep.holdout_start} | rules={rep.rules_fingerprint}",
        f"Dev ({d.start:%Y-%m-%d} -> {d.end:%Y-%m-%d}): "
        f"ret {d.return_pct:+.2f}% (b&h {d.buy_hold_pct:+.2f}%) | Sharpe {d.sharpe:.2f} (luck SR0 {luck_sr:.2f}) | "
        f"DSR {rep.dsr_dev:.3f} (n={rep.n_trials} trials) | trades {d.trades}{gap_str} | PF {d.profit_factor:.2f} | maxDD {d.max_drawdown_pct:.2f}%",
        f"  Folds Sharpe: {list(rep.folds_sharpe)} ({sum(s > 0 for s in rep.folds_sharpe)}/{len(rep.folds_sharpe)} positive)",
    ]
    if rep.cost_stress is not None:
        cs = rep.cost_stress
        lines.append(f"  2x Cost Stress: ret {cs.return_pct:+.2f}% | Sharpe {cs.sharpe:.2f}")
    if rep.delay_stress is not None:
        ds = rep.delay_stress
        lines.append(f"  1-bar Delay Stress: ret {ds.return_pct:+.2f}% | Sharpe {ds.sharpe:.2f}")
    if rep.ex_top_days is not None:
        et = rep.ex_top_days
        lines.append(
            f"  Ex-Top-{et.dropped} Days ({et.active_days} active): "
            f"ret {et.ex_return_pct:+.2f}% | Sharpe {et.ex_sharpe:.2f} | top-{et.dropped} share {et.top_k_share_pct:.1f}%"
        )
    if rep.daily_t is not None or rep.years_to_t2 is not None:
        t_str = f"t={rep.daily_t:+.2f} ({rep.distinct_entry_days} entry days)" if rep.daily_t is not None else "t=n/a"
        y_str = f" | fwd yrs for t=2: {rep.years_to_t2:.1f}y" if rep.years_to_t2 is not None else ""
        lines.append(f"  Clustered Trade Stat: {t_str}{y_str}")
    if rep.random_entry is not None:
        re_ = rep.random_entry
        lines.append(
            f"  Random-Entry Control ({re_.n_draws} draws, {re_.trades_used} trades): "
            f"real {re_.real_mean_pct:+.3f}% vs rand {re_.random_mean_pct:+.3f}% "
            f"(beats {re_.beats_pct:.1f}%, p={re_.p_value:.4f})"
        )
    if rep.neighbours_tested:
        lines.append(f"  Neighbours: {rep.neighbours_positive}/{rep.neighbours_tested} positive")
    if rep.mcpt is not None:
        m = rep.mcpt
        lines.append(
            f"  MCPT ({m.n_permutations} perms): p={m.p_value:.4f} | "
            f"real Sharpe {m.real_sharpe:.2f} vs mean perm {m.mean_perm_sharpe:.2f} "
            f"({m.exceedances}/{m.n_permutations} >= real)"
        )
    if rep.mc_dd is not None:
        mc = rep.mc_dd
        lines.append(
            f"  MC Trade-DD ({mc.n_sims}x reshuffle, {mc.n_trades} trades): "
            f"real {mc.real_max_dd_pct:.2f}% | med {mc.median_dd_pct:.2f}% | "
            f"p95 {mc.p95_dd_pct:.2f}% ({mc.dd_ratio_p95:.2f}x) | p99 {mc.p99_dd_pct:.2f}%"
        )
    if rep.pool_cscv is not None and rep.pool_spa is not None:
        pc, ps = rep.pool_cscv, rep.pool_spa
        pbo_flag = "PASS" if pc.pbo < 0.05 else ("MARGINAL" if pc.pbo <= 0.15 else "REJECT")
        lines.append(
            f"  Pool Overfit ({pc.n_variants} syms, {pc.n_blocks} blks): "
            f"PBO {pc.pbo * 100:.1f}% [{pbo_flag}] (med OOS rank {pc.median_oos_rank_pct:.1f}%) | "
            f"SPA {ps.spa_beats_luck_pct:.1f}% (RC {ps.rc_beats_luck_pct:.1f}%, best={ps.best_variant})"
        )
    lines.append(f"  Dev verdict: {'PASS' if rep.dev_passed else 'FAIL — ' + '; '.join(rep.dev_fails)}")

    if rep.holdout is not None:
        h = rep.holdout
        lines.append(
            f"Locked Holdout ({h.start:%Y-%m-%d} -> {h.end:%Y-%m-%d}, touches={rep.holdout_touches_30d}/30d, {rep.holdout_touches_ever} ever): "
            f"ret {h.return_pct:+.2f}% (b&h {h.buy_hold_pct:+.2f}%) | Sharpe {h.sharpe:.2f} | "
            f"DSR {rep.dsr_holdout:.3f} | trades {h.trades} | PF {h.profit_factor:.2f} | worstDay {h.worst_day_pct:.2f}%"
        )
        lines.append(f"  Holdout verdict: {'PAPER' if rep.holdout_passed else 'FAIL — ' + '; '.join(rep.holdout_fails)}")
    elif rep.holdout_fails:
        lines.append(f"Holdout: {'; '.join(rep.holdout_fails)}")
    else:
        lines.append(
            f"Holdout: locked (not touched; touches={rep.holdout_touches_30d}/30d). Pass --check-holdout to grade."
        )
    return "\n".join(lines)
