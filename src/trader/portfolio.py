"""Multi-sleeve portfolio combiner & diversification audit (Prompt 11B).

Aligns daily return streams across deployed sleeves, computes correlation matrix,
compares deployed vs equal-weight vs inverse-volatility books, and measures leave-one-out
marginal Sharpe and drawdown contribution of each sleeve.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252.0


@dataclass(frozen=True)
class SleeveStats:
    name: str
    weight: float
    ann_ret_pct: float
    ann_vol_pct: float
    sharpe: float
    max_dd_pct: float
    worst_day_pct: float
    active_pct: float
    beta_spy: float | None


@dataclass(frozen=True)
class BookStats:
    label: str
    gross_weight: float
    ann_ret_pct: float
    ann_vol_pct: float
    sharpe: float
    max_dd_pct: float
    worst_day_pct: float
    beta_spy: float | None


@dataclass(frozen=True)
class MarginalImpact:
    name: str
    weight: float
    corr_to_rest: float
    sharpe_without: float
    delta_sharpe: float
    max_dd_without_pct: float
    delta_max_dd_pct: float  # negative = adding this sleeve REDUCED max drawdown


@dataclass(frozen=True)
class PortfolioAudit:
    start: str
    end: str
    days: int
    sleeves: tuple[SleeveStats, ...]
    corr_matrix: dict[str, dict[str, float]]
    high_corr_pairs: tuple[tuple[str, str, float], ...]
    books: tuple[BookStats, ...]
    marginals: tuple[MarginalImpact, ...]
    effective_bets: float = 0.0


def align_return_streams(streams: Mapping[str, pd.Series]) -> pd.DataFrame:
    """Align daily return series on normalized calendar dates (outer join, fillna 0.0)."""
    norm: dict[str, pd.Series] = {}
    for name, ser in streams.items():
        if ser is None or len(ser) == 0:
            continue
        tmp = ser.copy().dropna().astype(float)
        idx = pd.DatetimeIndex(pd.to_datetime(tmp.index))
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        tmp.index = idx.normalize()
        tmp = tmp[~tmp.index.duplicated(keep="last")]
        norm[name] = tmp
    if not norm:
        return pd.DataFrame()
    mat = pd.DataFrame(norm).sort_index().fillna(0.0)
    nonzero = (mat.abs().sum(axis=1) > 0.0)
    if nonzero.any():
        first_idx = nonzero.idxmax()
        mat = mat.loc[first_idx:]
    return mat


def _series_metrics(r: pd.Series, bench: pd.Series | None = None) -> tuple[float, float, float, float, float, float | None]:
    arr = r.to_numpy(dtype=np.float64)
    if len(arr) < 2:
        return 0.0, 0.0, 0.0, 0.0, 0.0, None
    mean_d = float(arr.mean())
    sd_d = float(arr.std(ddof=1))
    ann_ret = mean_d * TRADING_DAYS * 100.0
    ann_vol = sd_d * math.sqrt(TRADING_DAYS) * 100.0
    sharpe = (math.sqrt(TRADING_DAYS) * mean_d / sd_d) if sd_d > 1e-12 else 0.0
    eq = np.cumprod(1.0 + np.clip(arr, -0.999, None))
    peaks = np.maximum.accumulate(np.concatenate(([1.0], eq)))[1:]
    max_dd = float(np.max((peaks - eq) / peaks) * 100.0)
    worst_day = float(np.min(arr) * 100.0)
    beta: float | None = None
    if bench is not None and len(bench) == len(r):
        b = bench.to_numpy(dtype=np.float64)
        var_b = float(np.var(b, ddof=1))
        if var_b > 1e-12:
            cov = float(np.cov(arr, b, ddof=1)[0, 1])
            beta = cov / var_b
    return ann_ret, ann_vol, sharpe, max_dd, worst_day, beta


def _book_stats(label: str, mat: pd.DataFrame, weights: dict[str, float], bench: pd.Series | None) -> BookStats:
    cols = list(mat.columns)
    w_vec = np.array([float(weights.get(c, 0.0)) for c in cols], dtype=np.float64)
    port = pd.Series(mat.to_numpy(dtype=np.float64) @ w_vec, index=mat.index)
    ar, av, sr, dd, wd, beta = _series_metrics(port, bench)
    return BookStats(
        label=label,
        gross_weight=round(float(np.sum(np.abs(w_vec))), 3),
        ann_ret_pct=round(ar, 2),
        ann_vol_pct=round(av, 2),
        sharpe=round(sr, 2),
        max_dd_pct=round(dd, 2),
        worst_day_pct=round(wd, 2),
        beta_spy=round(beta, 2) if beta is not None else None,
    )


def analyze_portfolio(
    streams: Mapping[str, pd.Series],
    weights: Mapping[str, float],
    *,
    benchmark: pd.Series | None = None,
    corr_threshold: float = 0.50,
) -> PortfolioAudit:
    """Compute correlation matrix, book weighting comparisons, and marginal sleeve impacts."""
    mat = align_return_streams(streams)
    if mat.empty:
        raise ValueError("no aligned return streams provided")
    cols = list(mat.columns)

    bench_aligned: pd.Series | None = None
    if benchmark is not None and not benchmark.empty:
        b = benchmark.copy().dropna().astype(float)
        idx = pd.DatetimeIndex(pd.to_datetime(b.index))
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        b.index = idx.normalize()
        b = b[~b.index.duplicated(keep="last")]
        bench_aligned = b.reindex(mat.index).fillna(0.0)

    # Sleeve stats
    sleeves: list[SleeveStats] = []
    vols: dict[str, float] = {}
    for c in cols:
        ser = mat[c]
        ar, av, sr, dd, wd, beta = _series_metrics(ser, bench_aligned)
        vols[c] = av
        active = float((ser.abs() > 1e-10).mean() * 100.0)
        sleeves.append(
            SleeveStats(
                name=c,
                weight=round(float(weights.get(c, 0.0)), 3),
                ann_ret_pct=round(ar, 2),
                ann_vol_pct=round(av, 2),
                sharpe=round(sr, 2),
                max_dd_pct=round(dd, 2),
                worst_day_pct=round(wd, 2),
                active_pct=round(active, 1),
                beta_spy=round(beta, 2) if beta is not None else None,
            )
        )

    # Correlation matrix, effective independent bets (eigenvalue participation ratio), & high-corr pairs
    corr_df = mat.corr().fillna(0.0)
    corr_dict: dict[str, dict[str, float]] = {
        r: {c: round(float(corr_df.loc[r, c]), 3) for c in cols} for r in cols
    }
    corr_mat = corr_df.to_numpy(dtype=np.float64, copy=True)
    np.fill_diagonal(corr_mat, 1.0)
    eigvals = np.maximum(np.linalg.eigvalsh(corr_mat), 0.0)
    eig_sq = float(np.sum(eigvals * eigvals))
    eff_bets = float((np.sum(eigvals) ** 2) / eig_sq) if eig_sq > 1e-12 else float(len(cols))
    high_pairs: list[tuple[str, str, float]] = []
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            val = float(corr_df.loc[a, b])
            if abs(val) >= corr_threshold:
                high_pairs.append((a, b, round(val, 3)))
    high_pairs.sort(key=lambda x: abs(x[2]), reverse=True)

    # Book comparisons: deployed (raw), deployed (normalized 1.0x), equal-weight, inverse-vol
    raw_w = {c: float(weights.get(c, 0.0)) for c in cols}
    gross = sum(abs(v) for v in raw_w.values())
    norm_w = {c: (v / gross if gross > 0 else 0.0) for c, v in raw_w.items()}
    ew_w = {c: 1.0 / len(cols) for c in cols}
    inv_vol_raw = {c: (1.0 / vols[c] if vols[c] > 1e-6 else 0.0) for c in cols}
    inv_sum = sum(inv_vol_raw.values())
    iv_w = {c: (v / inv_sum if inv_sum > 0 else 1.0 / len(cols)) for c, v in inv_vol_raw.items()}

    books = [
        _book_stats("deployed (raw)", mat, raw_w, bench_aligned),
        _book_stats("deployed (norm 1x)", mat, norm_w, bench_aligned),
        _book_stats("equal-weight (1x)", mat, ew_w, bench_aligned),
        _book_stats("inverse-vol (1x)", mat, iv_w, bench_aligned),
    ]

    # Leave-one-out marginal contribution relative to normalized deployed weights
    base_book = books[1]
    marginals: list[MarginalImpact] = []
    for c in cols:
        rest_cols = [x for x in cols if x != c]
        if not rest_cols:
            continue
        rest_w = {x: norm_w[x] for x in rest_cols}
        rest_sum = sum(abs(v) for v in rest_w.values())
        if rest_sum <= 1e-12:
            continue
        rest_w_norm = {x: v / rest_sum for x, v in rest_w.items()}
        rest_ret = pd.Series(
            mat[rest_cols].to_numpy(dtype=np.float64) @ np.array([rest_w_norm[x] for x in rest_cols]),
            index=mat.index,
        )
        _, _, sr_wo, dd_wo, _, _ = _series_metrics(rest_ret, bench_aligned)
        sd_c = float(mat[c].std(ddof=1))
        sd_r = float(rest_ret.std(ddof=1))
        corr_r = float(mat[c].corr(rest_ret)) if (sd_c > 1e-12 and sd_r > 1e-12) else 0.0
        if math.isnan(corr_r):
            corr_r = 0.0
        marginals.append(
            MarginalImpact(
                name=c,
                weight=round(norm_w[c], 3),
                corr_to_rest=round(corr_r, 3),
                sharpe_without=round(sr_wo, 2),
                delta_sharpe=round(base_book.sharpe - sr_wo, 2),
                max_dd_without_pct=round(dd_wo, 2),
                delta_max_dd_pct=round(base_book.max_dd_pct - dd_wo, 2),
            )
        )
    marginals.sort(key=lambda m: m.delta_sharpe, reverse=True)

    return PortfolioAudit(
        start=str(mat.index[0].date()),
        end=str(mat.index[-1].date()),
        days=len(mat),
        sleeves=tuple(sleeves),
        corr_matrix=corr_dict,
        high_corr_pairs=tuple(high_pairs),
        books=tuple(books),
        marginals=tuple(marginals),
        effective_bets=round(eff_bets, 2),
    )


def render_portfolio_audit(audit: PortfolioAudit, *, title: str = "Portfolio Diversification Audit") -> str:
    eff_str = f" | effective bets: {audit.effective_bets:.2f}/{len(audit.sleeves)}" if audit.sleeves else ""
    lines = [
        f"{title} ({audit.start} -> {audit.end}, {audit.days} trading days{eff_str})",
        "",
        "Sleeves:",
        f"  {'Sleeve':<24} {'Wt':>5} {'Ann%':>7} {'Vol%':>6} {'SR':>6} {'DD%':>6} {'WrstD%':>7} {'Act%':>6} {'Beta':>6}",
    ]
    for s in audit.sleeves:
        btxt = f"{s.beta_spy:+.2f}" if s.beta_spy is not None else "n/a"
        lines.append(
            f"  {s.name:<24} {s.weight:5.2f} {s.ann_ret_pct:+6.1f}% {s.ann_vol_pct:5.1f}% "
            f"{s.sharpe:+6.2f} {s.max_dd_pct:5.1f}% {s.worst_day_pct:+6.2f}% {s.active_pct:5.1f}% {btxt:>6}"
        )

    lines.extend(["", "Book Combinations:"])
    lines.append(f"  {'Book':<22} {'Gross':>6} {'Ann%':>7} {'Vol%':>6} {'SR':>6} {'DD%':>6} {'WrstD%':>7} {'Beta':>6}")
    for b in audit.books:
        btxt = f"{b.beta_spy:+.2f}" if b.beta_spy is not None else "n/a"
        lines.append(
            f"  {b.label:<22} {b.gross_weight:5.2f}x {b.ann_ret_pct:+6.1f}% {b.ann_vol_pct:5.1f}% "
            f"{b.sharpe:+6.2f} {b.max_dd_pct:5.1f}% {b.worst_day_pct:+6.2f}% {btxt:>6}"
        )

    lines.extend(["", "Leave-One-Out Marginal Contribution (vs deployed norm 1x):"])
    lines.append(f"  {'Sleeve':<24} {'NormW':>6} {'CorrR':>6} {'SR_wo':>6} {'dSR':>6} {'DD_wo%':>7} {'dDD%':>7}")
    for m in audit.marginals:
        lines.append(
            f"  {m.name:<24} {m.weight:6.3f} {m.corr_to_rest:+6.2f} {m.sharpe_without:+6.2f} "
            f"{m.delta_sharpe:+6.2f} {m.max_dd_without_pct:6.1f}% {m.delta_max_dd_pct:+6.1f}%"
        )

    if audit.high_corr_pairs:
        lines.extend(["", "High-Correlation Pairs (|r| >= 0.50):"])
        for a, b, r in audit.high_corr_pairs[:12]:
            lines.append(f"  {a:<24} ~ {b:<24} r = {r:+.3f}")
    else:
        lines.extend(["", "High-Correlation Pairs (|r| >= 0.50): none"])
    return "\n".join(lines)
