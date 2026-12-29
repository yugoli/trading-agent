"""Tests for two-stage verifier: DSR, trial ledger, locked holdout, fold & neighbour checks."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from tests.conftest import make_bars
from trader import strategies  # noqa: F401
from trader.backtest import split_locked, walk_forward_locked
from trader.strategy import REGISTRY, StrategySpec
from trader.report import pool_overfit_audit, run_comparison_dev_only
from trader.verifier import (
    CSCVResult,
    ExTopDaysResult,
    MonteCarloDDResult,
    RandomEntryResult,
    SPAResult,
    TrialLedger,
    VerifierError,
    coach_view,
    cscv_pbo,
    daily_clustered_t,
    deflated_sharpe,
    dsr_sensitivity,
    ex_top_days,
    expected_max_sharpe,
    fold_sharpes,
    forward_stretch_percentile,
    hansen_spa_test,
    load_verifier_rules,
    mcpt_test,
    monte_carlo_trade_dd,
    permute_bars,
    random_entry_control,
    render_verification,
    rules_fingerprint,
    strategy_fingerprint,
    verify_strategy,
    years_to_significance,
)


def test_deflated_sharpe_penalizes_multiple_trials():
    rng = np.random.default_rng(42)
    # Modest positive edge (~1.0 annualized Sharpe)
    r = pd.Series(rng.normal(0.0007, 0.01, size=252))
    dsr_1 = deflated_sharpe(r, n_trials=1)
    dsr_50 = deflated_sharpe(r, n_trials=50)
    dsr_500 = deflated_sharpe(r, n_trials=500)
    assert 0.0 <= dsr_500 < dsr_50 < dsr_1 <= 1.0


def test_deflated_sharpe_edge_cases():
    assert deflated_sharpe(pd.Series([0.0] * 30), n_trials=1) == 0.0
    assert deflated_sharpe(pd.Series([0.01, -0.01, 0.01]), n_trials=1) == 0.0
    # Overwhelmingly strong edge stays near 1.0 even after many trials
    strong = pd.Series([0.01, 0.012, 0.008, 0.011] * 80)
    assert deflated_sharpe(strong, n_trials=200) > 0.99


def test_fold_sharpes_splits_chronologically():
    r = pd.Series([0.01, 0.02] * 10 + [-0.02, -0.01] * 10)
    folds = fold_sharpes(r, k=2)
    assert len(folds) == 2
    assert folds[0] > 0 and folds[1] < 0


def test_locked_split_is_immutable_when_new_data_arrives():
    bars_full = make_bars(days=40, seed=3)
    dates = sorted(set(bars_full.index.normalize()))
    cutoff = str(dates[25].date())
    bars_earlier = bars_full[bars_full.index < dates[35]]

    dev1, ho1 = split_locked(bars_earlier, cutoff)
    dev2, ho2 = split_locked(bars_full, cutoff)
    # Adding 5 more days grows holdout without touching a single bar of dev
    pd.testing.assert_frame_equal(dev1, dev2)
    assert len(ho2) > len(ho1)

    is1, _ = walk_forward_locked(REGISTRY["sma_cross"], bars_earlier, cutoff, cost_bps=2.0)
    is2, _ = walk_forward_locked(REGISTRY["sma_cross"], bars_full, cutoff, cost_bps=2.0)
    assert is1.return_pct == is2.return_pct and is1.trades == is2.trades


def test_locked_split_warms_up_long_lookback_before_holdout():
    # 210-bar uptrend -> 3-bar dip inside a 20-bar locked holdout (< 200 bars) must still trigger rsi2_swing
    idx = pd.bdate_range("2025-01-02", periods=230, tz="America/New_York")
    closes = [100.0 + i * 0.5 for i in range(212)] + [200.0, 195.0, 190.0, 196.0, 202.0] + [203.0] * 13
    df = pd.DataFrame(
        {"Open": closes, "High": closes, "Low": closes, "Close": closes, "Volume": 1_000_000},
        index=idx,
    )
    cutoff = str(idx[210].date())  # only 20 bars in holdout, far shorter than 200-bar SMA
    _, ho = walk_forward_locked(REGISTRY["rsi2_swing"], df, cutoff, cost_bps=0.0)
    assert ho.trades >= 1


def _rules(holdout_start: str, **overrides) -> dict:
    base = {
        "holdout_start": holdout_start,
        "holdout_touches_per_30d": 1,
        "external_trials": 5,
        "dev": {
            "min_trades": 1,
            "min_sharpe": -10.0,
            "folds": 2,
            "min_positive_folds": 0,
            "min_deflated_sharpe": 0.0,
            "cost_stress_mult": 2.0,
            "min_neighbour_share": 0.5,
            "mcpt_permutations": 0,
            "mcpt_max_pvalue": 0.05,
        },
        "holdout": {
            "min_trades": 1,
            "min_sharpe": -10.0,
            "min_profit_factor": 0.0,
            "min_deflated_sharpe": 0.0,
            "worst_day_pct": -50.0,
        },
    }
    base.update(overrides)
    return base


def test_verifier_two_stage_touch_budget_and_coach_view(tmp_path):
    bars = make_bars(days=30, drift=0.04, seed=1)
    cutoff = str(sorted(set(bars.index.normalize()))[20].date())
    rules_path = tmp_path / "verifier.json"
    rules_path.write_text(json.dumps(_rules(cutoff)))
    rules = load_verifier_rules(rules_path)
    ledger = TrialLedger(tmp_path / "trials.jsonl")
    ideas_path = tmp_path / "ideas.json"
    ideas_path.write_text("[]")

    always_long = StrategySpec("always_long", "test", "5m", lambda b: pd.Series(1.0, index=b.index), edge="test")

    # 1) Dev-only check does not spend a holdout touch
    rep1 = verify_strategy(
        always_long, bars, rules, ledger, symbol="SPY", cost_bps=1.0,
        ideas_path=ideas_path, check_holdout=False, rules_path=rules_path,
    )
    assert rep1.dev_passed is True
    assert rep1.holdout is None
    assert rep1.n_trials == 6  # 5 external + 1 current
    assert ledger.holdout_touches() == (0, 0)

    # 2) Holdout check spends the 1 allowed touch and hides holdout from coach_view
    rep2 = verify_strategy(
        always_long, bars, rules, ledger, symbol="SPY", cost_bps=1.0,
        ideas_path=ideas_path, check_holdout=True, rules_path=rules_path,
    )
    assert rep2.holdout is not None
    assert rep2.holdout_passed is True
    assert ledger.holdout_touches() == (1, 1)
    cv = coach_view(rep2.record)
    assert "holdout" not in cv and "dsr_holdout" not in cv and cv["went_to_holdout"] is True
    assert "Locked Holdout" in render_verification(rep2)

    # 3) Second holdout request within 30d is blocked by rolling touch budget
    rep3 = verify_strategy(
        always_long, bars, rules, ledger, symbol="SPY", cost_bps=1.0,
        ideas_path=ideas_path, check_holdout=True, rules_path=rules_path,
    )
    assert rep3.holdout is None
    assert rep3.holdout_passed is False
    assert any("budget exhausted" in f for f in rep3.holdout_fails)


def test_load_verifier_rules_validates_schema(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    with pytest.raises(VerifierError, match="missing required keys"):
        load_verifier_rules(bad)
    assert len(rules_fingerprint(bad)) == 12


def test_permute_bars_preserves_endpoints_ohlc_validity_and_drift():
    bars = make_bars(days=15, drift=0.05, seed=7)
    perm = permute_bars(bars, np.random.default_rng(123))

    assert list(perm.index) == list(bars.index)
    assert np.isclose(perm["Open"].iloc[0], bars["Open"].iloc[0], rtol=1e-10)
    # Total Buy & Hold return (Close[-1] / Open[0]) is preserved exactly
    assert np.isclose(perm["Close"].iloc[-1], bars["Close"].iloc[-1], rtol=1e-9)
    # Valid OHLC geometry on every bar
    assert (perm["High"] >= perm[["Open", "Close"]].max(axis=1) - 1e-12).all()
    assert (perm["Low"] <= perm[["Open", "Close"]].min(axis=1) + 1e-12).all()
    assert (perm["Open"] > 0).all()
    # Path actually changed
    assert not np.allclose(perm["Close"].to_numpy(), bars["Close"].to_numpy())


def test_mcpt_rejects_pure_drift_always_long_and_passes_real_pattern():
    # Pure drift: always_long has identical drift on real & permuted bars -> high p-value
    bars = make_bars(days=30, drift=0.04, seed=2)
    always_long = StrategySpec("always_long", "test", "5m", lambda b: pd.Series(1.0, index=b.index), edge="test")
    res_drift = mcpt_test(always_long, bars, cost_bps=1.0, n_permutations=60, seed=42)
    assert res_drift.p_value > 0.20

    # Genuine serial pattern: deterministic alternating up/down daily bars -> mean-reversion beats random paths
    idx = pd.bdate_range("2024-01-02", periods=160, tz="America/New_York")
    rets = np.array([0.02 if i % 2 == 0 else -0.015 for i in range(len(idx))])
    opens = 100.0 * np.cumprod(1.0 + np.concatenate(([0.0], rets[:-1])))
    closes = opens * (1.0 + rets)
    highs = np.maximum(opens, closes) * 1.002
    lows = np.minimum(opens, closes) * 0.998
    osc_bars = pd.DataFrame(
        {"Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": 1_000_000},
        index=idx,
    )
    # Causal mean-reversion: buy after a down day
    buy_dip = StrategySpec(
        "buy_dip",
        "test",
        "1d",
        lambda b: (b["Close"] < b["Open"]).astype(float),
        edge="test",
    )
    res_edge = mcpt_test(buy_dip, osc_bars, cost_bps=0.0, n_permutations=60, seed=42)
    assert res_edge.p_value < 0.05
    assert res_edge.real_sharpe > res_edge.mean_perm_sharpe


def test_verifier_mcpt_gate_blocks_always_long_and_exposes_in_coach_view(tmp_path):
    bars = make_bars(days=30, drift=0.04, seed=1)
    cutoff = str(sorted(set(bars.index.normalize()))[20].date())
    cfg = _rules(cutoff)
    cfg["dev"]["mcpt_permutations"] = 40
    cfg["dev"]["mcpt_max_pvalue"] = 0.05
    rules_path = tmp_path / "verifier.json"
    rules_path.write_text(json.dumps(cfg))
    rules = load_verifier_rules(rules_path)
    ledger = TrialLedger(tmp_path / "trials.jsonl")
    ideas_path = tmp_path / "ideas.json"
    ideas_path.write_text("[]")

    always_long = StrategySpec("always_long", "test", "5m", lambda b: pd.Series(1.0, index=b.index), edge="test")
    rep = verify_strategy(
        always_long, bars, rules, ledger, symbol="SPY", cost_bps=1.0,
        ideas_path=ideas_path, check_holdout=False, rules_path=rules_path,
    )
    assert rep.mcpt is not None
    assert rep.dev_passed is False
    assert any("MCPT" in f for f in rep.dev_fails)
    assert "MCPT" in render_verification(rep)
    cv = coach_view(rep.record)
    assert cv["mcpt"]["n_permutations"] == 40
    assert cv["mcpt"]["p_value"] > 0.05


def test_expected_max_sharpe_and_dsr_sensitivity():
    assert expected_max_sharpe(1, 0.01) == 0.0
    sr_50 = expected_max_sharpe(50, 1.0 / 252)
    sr_200 = expected_max_sharpe(200, 1.0 / 252)
    sr_1000 = expected_max_sharpe(1000, 1.0 / 252)
    assert 0.0 < sr_50 < sr_200 < sr_1000

    rng = np.random.default_rng(7)
    r = pd.Series(rng.normal(0.0008, 0.01, size=500))
    ladder = dsr_sensitivity(r, trial_counts=(50, 200, 1000))
    assert [row["n_trials"] for row in ladder] == [50, 200, 1000]
    assert ladder[0]["dsr"] >= ladder[1]["dsr"] >= ladder[2]["dsr"]
    assert ladder[0]["luck_sharpe_ann"] < ladder[1]["luck_sharpe_ann"] < ladder[2]["luck_sharpe_ann"]


def test_cscv_pbo_separates_noise_from_real_edge():
    rng = np.random.default_rng(123)
    noise = pd.DataFrame(rng.normal(0.0, 0.01, size=(800, 12)), columns=[f"v{i}" for i in range(12)])
    res_noise = cscv_pbo(noise, n_blocks=16)
    assert isinstance(res_noise, CSCVResult)
    assert res_noise.n_blocks == 16
    assert res_noise.n_combinations == 12870
    assert res_noise.pbo > 0.30

    planted = noise.copy()
    planted["winner"] = rng.normal(0.0020, 0.01, size=800)  # ~3.1 ann Sharpe
    res_edge = cscv_pbo(planted, n_blocks=16)
    assert res_edge.pbo < 0.05
    assert res_edge.median_oos_rank_pct > 85.0

    with pytest.raises(VerifierError):
        cscv_pbo(noise[["v0"]])
    with pytest.raises(VerifierError):
        cscv_pbo(noise, n_blocks=7)


def test_hansen_spa_and_white_rc_block_bootstrap():
    rng = np.random.default_rng(123)
    noise = pd.DataFrame(rng.normal(0.0, 0.01, size=(400, 12)), columns=[f"s{i}" for i in range(12)])
    res_noise = hansen_spa_test(noise, n_bootstrap=500, avg_block_len=5.0, seed=42)
    assert isinstance(res_noise, SPAResult)
    assert res_noise.spa_p_value > 0.05
    assert res_noise.spa_beats_luck_pct < 95.0

    # Plant 1 genuine winner + several clearly dominated negative strategies
    planted = noise.copy()
    for col in ("s0", "s1", "s2", "s3"):
        planted[col] = rng.normal(-0.0025, 0.01, size=400)
    planted["true_edge"] = rng.normal(0.0018, 0.01, size=400)
    res_edge = hansen_spa_test(planted, n_bootstrap=500, avg_block_len=5.0, seed=42)
    assert res_edge.best_variant == "true_edge"
    assert res_edge.spa_p_value < 0.05
    assert res_edge.spa_beats_luck_pct > 95.0
    assert res_edge.spa_p_value <= res_edge.rc_p_value + 1e-9


def test_strategy_fingerprint_stable_and_sensitive():
    s1 = StrategySpec("a", "test", "5m", lambda b: pd.Series(0.0, index=b.index), edge="test")
    s2 = StrategySpec("a", "test", "15m", s1.fn, edge="test")
    fp1 = strategy_fingerprint(s1)
    assert len(fp1) == 12
    assert fp1 == strategy_fingerprint(s1)
    assert fp1 != strategy_fingerprint(s2)


def test_record_trial_counts_without_burning_holdout_touches_and_dedups_ideas(tmp_path):
    bars = make_bars(days=30, drift=0.04, seed=9)
    cutoff = str(sorted(set(bars.index.normalize()))[20].date())
    dev_b, ho_b = split_locked(bars, cutoff)
    spec = StrategySpec("always_long", "test", "5m", lambda b: pd.Series(1.0, index=b.index), edge="test")

    from trader.backtest import run_backtest

    dev_res = run_backtest(spec, dev_b, cost_bps=2.0)
    ho_res = run_backtest(spec, ho_b, cost_bps=2.0)

    ideas_path = tmp_path / "ideas.json"
    ideas_path.write_text(
        json.dumps(
            [
                {
                    "id": "2026-12-01-a",
                    "created": "2026-12-01",
                    "title": "Idea A",
                    "source": "https://example.com/a",
                    "edge": "e",
                    "rules": "r",
                    "symbols": ["SPY"],
                    "status": "rejected",
                },
                {
                    "id": "2026-12-01-b",
                    "created": "2026-12-01",
                    "title": "Idea B",
                    "source": "https://example.com/b",
                    "edge": "e",
                    "rules": "r",
                    "symbols": ["QQQ"],
                    "status": "rejected",
                },
            ]
        )
    )
    ledger = TrialLedger(tmp_path / "trials.jsonl")
    rules = _rules(cutoff, external_trials=10)

    for kind, iid in (("backtest", "2026-12-01-a"), ("compare", "2026-12-01-a"), ("pair", "")):
        ledger.record_trial(
            kind=kind,
            strategy="always_long",
            symbol="SPY",
            short_symbol="SH" if kind == "pair" else "",
            cost_bps=2.0,
            dev_result=dev_res,
            holdout_result=ho_res,
            spec_hash=strategy_fingerprint(spec),
            idea_id=iid,
        )

    counts = ledger.trial_count(rules, ideas_path=ideas_path)
    # 3 ledger rows + 1 undeduped idea (2026-12-01-b; -a is already in ledger) + 10 external
    assert counts == {"ledger": 3, "ideas": 1, "external": 10, "total": 14}
    # Non-verify trials must NEVER burn locked holdout touches
    assert ledger.holdout_touches() == (0, 0)
    # sr_variance incorporates logged dev_sr_daily
    assert ledger.sr_variance([], 252) > 0.0


def test_verify_signed_pair_requires_and_uses_inverse_leg(tmp_path):
    long_bars = make_bars(days=30, drift=0.04, seed=5)
    short_bars = long_bars.copy()
    for col in ("Open", "High", "Low", "Close"):
        short_bars[col] = 10000.0 / long_bars[col]
    cutoff = str(sorted(set(long_bars.index.normalize()))[20].date())
    cfg = _rules(cutoff)
    cfg["dev"]["mcpt_permutations"] = 20
    cfg["dev"]["mcpt_max_pvalue"] = 1.0
    rules_path = tmp_path / "verifier.json"
    rules_path.write_text(json.dumps(cfg))
    rules = load_verifier_rules(rules_path)
    ledger = TrialLedger(tmp_path / "trials.jsonl")
    ideas_path = tmp_path / "ideas.json"
    ideas_path.write_text("[]")

    signed_spec = StrategySpec(
        "signed_long",
        "test",
        "5m",
        lambda b: pd.Series(0.5, index=b.index),
        edge="test signed",
        signed=True,
    )

    with pytest.raises(VerifierError, match="--short-symbol"):
        verify_strategy(
            signed_spec, long_bars, rules, ledger, symbol="SPY",
            ideas_path=ideas_path, rules_path=rules_path,
        )

    rep = verify_strategy(
        signed_spec, long_bars, rules, ledger, symbol="SPY", short_bars=short_bars,
        short_symbol="SH", idea_id="2026-12-25-pair", cost_bps=1.0,
        ideas_path=ideas_path, check_holdout=True, rules_path=rules_path,
    )
    assert rep.dev_passed is True
    assert rep.holdout is not None
    assert rep.mcpt is not None
    assert rep.record["short_symbol"] == "SH"
    assert rep.record["idea_id"] == "2026-12-25-pair"
    assert "SPY/SH" in render_verification(rep)
    assert ledger.holdout_touches() == (1, 1)


def test_run_comparison_dev_only_excludes_holdout(monkeypatch):
    bars = make_bars(days=30, drift=0.04, seed=11)
    dates = sorted(set(bars.index.normalize()))
    cutoff = str(dates[20].date())

    import trader.report as report_mod

    monkeypatch.setattr(report_mod, "load_bars", lambda *a, **kw: bars)
    rows = run_comparison_dev_only(
        ["SPY"], 30, "yahoo", cutoff, cost_bps=2.0, only_strategies={"sma_cross"}, folds=2
    )
    assert len(rows) == 1
    assert rows[0].dev.end.date() < dates[20].date()
    assert rows[0].folds_total == 2


def test_monte_carlo_trade_dd_and_backtest_trade_returns():
    # Alternating wins/losses: observed DD is small (peak 1.02 -> final trough ~0.99 -> 2.94%),
    # while reshuffled p95 DD is much larger due to loss clustering.
    seq = [0.02, -0.02] * 25
    res1 = monte_carlo_trade_dd(seq, n_sims=500, seed=7)
    res2 = monte_carlo_trade_dd(seq, n_sims=500, seed=7)
    assert isinstance(res1, MonteCarloDDResult)
    assert res1 == res2  # deterministic seed
    assert res1.n_trades == 50
    assert res1.real_max_dd_pct == pytest.approx(2.94, abs=0.02)
    assert res1.p99_dd_pct >= res1.p95_dd_pct >= res1.median_dd_pct > res1.real_max_dd_pct
    assert res1.dd_ratio_p95 > 1.5

    # Small sample edge case
    tiny = monte_carlo_trade_dd([0.05])
    assert tiny.real_max_dd_pct == 0.0 and tiny.dd_ratio_p95 == 0.0

    # run_backtest populates trade_returns
    from trader.backtest import run_backtest

    bars = make_bars(days=25, drift=0.02, seed=4)
    bt = run_backtest(REGISTRY["sma_cross"], bars, cost_bps=1.0)
    assert len(bt.trade_returns) == bt.trades


def test_pool_overfit_audit_and_verifier_mc_dd(tmp_path):
    rng = np.random.default_rng(19)
    idx = pd.bdate_range("2022-01-03", periods=200)
    streams = {f"S{i}": pd.Series(rng.normal(0.0, 0.01, size=200), index=idx) for i in range(6)}
    assert pool_overfit_audit({"S0": streams["S0"]}) is None
    audit = pool_overfit_audit(streams, n_bootstrap=200, seed=42)
    assert audit is not None
    cscv, spa = audit
    assert isinstance(cscv, CSCVResult) and isinstance(spa, SPAResult)
    assert cscv.n_variants == 6

    # Verify attaches mc_dd automatically when >= 5 trades
    bars = make_bars(days=30, drift=0.02, seed=2)
    cutoff = str(sorted(set(bars.index.normalize()))[22].date())
    rules_path = tmp_path / "verifier.json"
    rules_path.write_text(json.dumps(_rules(cutoff)))
    rules = load_verifier_rules(rules_path)
    ledger = TrialLedger(tmp_path / "trials.jsonl")
    ideas_path = tmp_path / "ideas.json"
    ideas_path.write_text("[]")
    rep = verify_strategy(
        REGISTRY["sma_cross"], bars, rules, ledger, symbol="SPY",
        ideas_path=ideas_path, rules_path=rules_path,
    )
    if rep.dev.trades >= 5:
        assert rep.mc_dd is not None
        assert "MC Trade-DD" in render_verification(rep)
        assert "mc_dd" in coach_view(rep.record)


def test_ex_top_days_detects_outlier_carried_strategy():
    idx = pd.bdate_range("2024-01-02", periods=60)
    # 55 small losing days (-0.1%) + 5 giant crash-rebound days (+4.0%) -> positive overall, negative ex-top-5
    vals = [-0.001] * 55 + [0.04] * 5
    r = pd.Series(vals, index=idx)
    res = ex_top_days(r, k=5)
    assert isinstance(res, ExTopDaysResult)
    assert res.full_return_pct > 10.0
    assert res.ex_return_pct < 0.0
    assert res.top_k_share_pct > 100.0
    assert res.dropped == 5

    # Steady positive edge survives dropping top 10 days
    steady = pd.Series([0.003] * 60, index=idx)
    res_steady = ex_top_days(steady, k=10)
    assert res_steady is not None
    assert res_steady.ex_return_pct > 10.0


def test_daily_clustered_t_years_to_significance_and_forward_stretch():
    # Clustering correlated same-day trades lowers t vs treating them as independent days
    rets = [0.02, 0.02, 0.02, 0.02, 0.01, 0.01, 0.01, 0.01, -0.01, -0.01, -0.01, -0.01, 0.015, 0.015, 0.015, 0.015, 0.005, 0.005, 0.005, 0.005]
    same_days = [f"2026-01-0{(i // 4) + 1}" for i in range(len(rets))]
    distinct_days = [f"2026-01-{i + 1:02d}" for i in range(len(rets))]
    t_clustered, k_c = daily_clustered_t(rets, same_days)
    t_indep, k_i = daily_clustered_t(rets, distinct_days)
    assert k_c == 5 and k_i == 20
    assert t_clustered is not None and t_indep is not None
    assert 0 < t_clustered < t_indep

    # Time to significance: daily Sharpe 0.063 (~1.0 ann Sharpe) needs ~4 years for t=2
    idx = pd.bdate_range("2024-01-02", periods=252)
    rng = np.random.default_rng(7)
    raw = rng.normal(0.0, 0.01, size=252)
    raw = (raw - raw.mean()) / raw.std(ddof=1) * 0.01 + 0.00063
    yrs = years_to_significance(pd.Series(raw, index=idx), target_t=2.0)
    assert yrs is not None and 3.5 <= yrs <= 4.5
    assert years_to_significance(pd.Series(-raw, index=idx)) is None

    # Forward stretch percentile: terrible forward sits near 0%, strong forward near 100%
    bt = [0.01, -0.005, 0.008, -0.004, 0.012, -0.003, 0.009, -0.002, 0.011, -0.001]
    assert forward_stretch_percentile(bt, [-0.05, -0.05]) == 0.0
    assert forward_stretch_percentile(bt, [0.05, 0.05]) == 100.0
    assert forward_stretch_percentile(bt, []) is None


def test_random_entry_control_separates_drift_from_timing_edge():
    # Alternating daily bars: buying after down days beats random entries
    idx = pd.bdate_range("2024-01-02", periods=200, tz="America/New_York")
    rets = np.array([0.02 if i % 2 == 0 else -0.015 for i in range(len(idx))])
    opens = 100.0 * np.cumprod(1.0 + np.concatenate(([0.0], rets[:-1])))
    closes = opens * (1.0 + rets)
    bars = pd.DataFrame(
        {"Open": opens, "High": np.maximum(opens, closes) * 1.002, "Low": np.minimum(opens, closes) * 0.998, "Close": closes, "Volume": 1e6},
        index=idx,
    )
    # Signal 1 on even days (so shift(1) holds odd-to-even? check: open[i+1]/open[i] - 1 == rets[i])
    # rets[i] == +0.02 on even i -> want held[i]=1 on even i -> target[i-1]=1 on odd i-1 (where close < open)
    target = (bars["Close"] < bars["Open"]).astype(float)
    res_good = random_entry_control(bars, target, n_draws=300, seed=42)
    assert isinstance(res_good, RandomEntryResult)
    assert res_good.trades_used >= 50
    assert res_good.beats_pct >= 99.0
    assert res_good.p_value < 0.02

    # Random-drift market, entering every 5th day -> should NOT beat 95% of random entries
    drift_bars = make_bars(days=60, freq="1D", drift=0.02, seed=13) if False else pd.DataFrame(
        {
            "Open": 100.0 * np.cumprod(1.0 + np.random.default_rng(13).normal(0.001, 0.01, size=200)),
            "High": 100.0,
            "Low": 100.0,
            "Close": 100.0,
            "Volume": 1e6,
        },
        index=idx,
    )
    drift_bars["Close"] = drift_bars["Open"] * 1.001
    drift_bars["High"] = drift_bars["Close"] * 1.002
    drift_bars["Low"] = drift_bars["Open"] * 0.998
    periodic = pd.Series([1.0 if i % 5 == 0 else 0.0 for i in range(len(idx))], index=idx)
    res_drift = random_entry_control(drift_bars, periodic, n_draws=300, seed=42)
    assert res_drift.beats_pct < 95.0


def test_verifier_strategy_ledger_gates_ex_top_days_delay_and_random_entry(tmp_path):
    idx = pd.bdate_range("2024-01-02", periods=200, tz="America/New_York")
    # Build alternating bars where 1-bar delay flips the sign of every trade
    rets = np.array([0.02 if i % 2 == 0 else -0.015 for i in range(len(idx))])
    opens = 100.0 * np.cumprod(1.0 + np.concatenate(([0.0], rets[:-1])))
    closes = opens * (1.0 + rets)
    bars = pd.DataFrame(
        {"Open": opens, "High": np.maximum(opens, closes) * 1.002, "Low": np.minimum(opens, closes) * 0.998, "Close": closes, "Volume": 1e6},
        index=idx,
    )
    cutoff = str(idx[160].date())
    cfg = _rules(cutoff)
    cfg["dev"]["require_ex_top_days_positive"] = True
    cfg["dev"]["ex_top_days_k"] = 5
    cfg["dev"]["require_delay_positive"] = True
    cfg["dev"]["random_entry_draws"] = 200
    cfg["dev"]["random_entry_min_beats"] = 0.95
    rules_path = tmp_path / "verifier.json"
    rules_path.write_text(json.dumps(cfg))
    rules = load_verifier_rules(rules_path)
    ledger = TrialLedger(tmp_path / "trials.jsonl")
    ideas_path = tmp_path / "ideas.json"
    ideas_path.write_text("[]")

    fragile = StrategySpec("fragile_osc", "test", "1d", lambda b: (b["Close"] < b["Open"]).astype(float), edge="test")
    rep = verify_strategy(
        fragile, bars, rules, ledger, symbol="SPY", cost_bps=0.0,
        ideas_path=ideas_path, rules_path=rules_path,
    )
    # Passes random-entry and ex-top-days, but fails 1-bar delay because 1 bar later buys the down day!
    assert rep.random_entry is not None and rep.random_entry.beats_pct >= 95.0
    assert rep.ex_top_days is not None and rep.ex_top_days.ex_return_pct > 0
    assert rep.delay_stress is not None and rep.delay_stress.return_pct < 0
    assert rep.dev_passed is False
    assert any("1-bar delay" in f for f in rep.dev_fails)
    rendered = render_verification(rep)
    assert "1-bar Delay Stress" in rendered and "Ex-Top-" in rendered and "Random-Entry Control" in rendered
    cv = coach_view(rep.record)
    assert "ex_top_days" in cv and "delay_stress_return_pct" in cv and "random_entry" in cv and "daily_t" in cv
