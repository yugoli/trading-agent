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
    "cost_stress_return_pct", "neighbours", "mcpt", "rules_fingerprint",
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


def daily_sharpe(daily_returns: pd.Series) -> float | None:
    r = daily_returns.dropna()
    if len(r) < 2:
        return None
    sd = float(r.std(ddof=1))
    return float(r.mean() / sd) if sd > 0 else None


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
    n = max(1, int(n_trials))
    sr0 = 0.0
    if n > 1:
        sr0 = math.sqrt(max(var_sr, 0.0)) * (
            (1.0 - _EULER_GAMMA) * _NORMAL.inv_cdf(1.0 - 1.0 / n)
            + _EULER_GAMMA * _NORMAL.inv_cdf(1.0 - 1.0 / (n * math.e))
        )
    denom = math.sqrt(max(1e-12, 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * (sr ** 2)))
    return float(_NORMAL.cdf((sr - sr0) * math.sqrt(t - 1) / denom))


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


def mcpt_test(
    spec: StrategySpec,
    bars: pd.DataFrame,
    *,
    cost_bps: float = DEFAULT_COST_BPS,
    n_permutations: int = 200,
    seed: int = 42,
    real_target: pd.Series | None = None,
) -> PermutationResult:
    """Run Monte Carlo Permutation Test on `bars` to separate timing alpha from market drift/noise."""
    if n_permutations <= 0:
        raise ValueError(f"n_permutations must be > 0, got {n_permutations}")
    target = target_positions(spec, bars) if real_target is None else real_target
    real_sr = _fast_sharpe(bars, target, cost_bps, signed=spec.signed)

    rng = np.random.default_rng(seed)
    perm_srs = np.empty(n_permutations, dtype=float)
    for i in range(n_permutations):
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

    def trial_count(
        self,
        rules: dict[str, Any],
        ideas_path: Path = IDEAS_FILE,
    ) -> dict[str, int]:
        recs = self.records()
        n_ledger = sum(1 for r in recs if "dev" in r)
        n_ideas = 0
        if ideas_path.exists():
            try:
                n_ideas = sum(1 for idea in load_ideas(ideas_path) if idea.status in TESTED_IDEA_STATUSES)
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
        """Return (touches in rolling `days`, touches ever)."""
        now = now or dt.datetime.now(dt.timezone.utc)
        stamps: list[dt.datetime] = []
        for rec in self.records():
            if "holdout" not in rec or rec["holdout"] is None:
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
) -> VerificationReport:
    """Run two-stage verification: dev first (always), locked holdout only if dev passes + requested."""
    dev_bars, hold_bars = split_locked(bars, rules["holdout_start"])
    full_target = target_positions(spec, bars)
    dev_target = full_target.loc[dev_bars.index]
    hold_target = full_target.loc[hold_bars.index]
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
    nb_tested = 0
    nb_positive = 0
    mcpt_res: PermutationResult | None = None
    if not dev_fails:
        stress_mult = float(dev_rules["cost_stress_mult"])
        cost_stress = run_backtest(spec, dev_bars, cash=cash, cost_bps=cost_bps * stress_mult, target=dev_target)
        if cost_stress.return_pct <= 0 or cost_stress.sharpe <= 0:
            dev_fails.append(
                f"fails {stress_mult:g}x cost stress ({cost_bps * stress_mult:g} bps): "
                f"ret {cost_stress.return_pct:.2f}%, Sharpe {cost_stress.sharpe:.2f}"
            )
        if neighbour_specs:
            nb_tested = len(neighbour_specs)
            for nspec in neighbour_specs:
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
                spec, dev_bars, cost_bps=cost_bps, n_permutations=n_perms, real_target=dev_target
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

    fp = rules_fingerprint(rules_path)
    rec: dict[str, Any] = {
        "strategy": spec.name,
        "symbol": symbol.upper(),
        "cost_bps": cost_bps,
        "holdout_start": str(rules["holdout_start"]),
        "rules_fingerprint": fp,
        "n_trials": n_trials,
        "dev": _result_summary(dev_res),
        "dev_sr_daily": round(dev_sr, 6) if dev_sr is not None else None,
        "folds_sharpe": folds,
        "dsr_dev": round(dsr_dev, 4),
        "cost_stress_return_pct": round(cost_stress.return_pct, 2) if cost_stress is not None else None,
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
    )


def coach_view(record: dict[str, Any]) -> dict[str, Any]:
    """Strip holdout metrics so an automated research agent can never overfit the locked holdout."""
    view = {k: record[k] for k in COACH_KEYS if k in record}
    view["went_to_holdout"] = record.get("holdout") is not None
    return json.loads(json.dumps(view, default=str))


def render_verification(rep: VerificationReport) -> str:
    d = rep.dev
    lines = [
        f"Verify {rep.strategy} on {rep.symbol} | holdout_start={rep.holdout_start} | rules={rep.rules_fingerprint}",
        f"Dev ({d.start:%Y-%m-%d} -> {d.end:%Y-%m-%d}): "
        f"ret {d.return_pct:+.2f}% (b&h {d.buy_hold_pct:+.2f}%) | Sharpe {d.sharpe:.2f} | "
        f"DSR {rep.dsr_dev:.3f} (n={rep.n_trials} trials) | trades {d.trades} | PF {d.profit_factor:.2f} | maxDD {d.max_drawdown_pct:.2f}%",
        f"  Folds Sharpe: {list(rep.folds_sharpe)} ({sum(s > 0 for s in rep.folds_sharpe)}/{len(rep.folds_sharpe)} positive)",
    ]
    if rep.cost_stress is not None:
        cs = rep.cost_stress
        lines.append(f"  2x Cost Stress: ret {cs.return_pct:+.2f}% | Sharpe {cs.sharpe:.2f}")
    if rep.neighbours_tested:
        lines.append(f"  Neighbours: {rep.neighbours_positive}/{rep.neighbours_tested} positive")
    if rep.mcpt is not None:
        m = rep.mcpt
        lines.append(
            f"  MCPT ({m.n_permutations} perms): p={m.p_value:.4f} | "
            f"real Sharpe {m.real_sharpe:.2f} vs mean perm {m.mean_perm_sharpe:.2f} "
            f"({m.exceedances}/{m.n_permutations} >= real)"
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
