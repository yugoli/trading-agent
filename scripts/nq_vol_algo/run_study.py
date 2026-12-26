"""Full research suite for NQ intraday volatility / unusual-move trend strategy (Tasks A-E).

Runs completely offline from cached Alpaca SIP 1m bars in data/cache/etf_1m/.
Saves structured JSON + markdown summary to reports/nq_vol_algo/.
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.nq_vol_algo.engine import (
    DEFAULT_CONSTANTS,
    StrategyConfig,
    compute_day_signals,
    fit_constants,
    load_sessions,
    precompute_yardsticks,
    run_backtest,
)
from scripts.nq_vol_algo.metrics import (
    AUTHOR_YEARLY,
    bootstrap_mean_test,
    bucket_breakdowns,
    deflated_sharpe_ratio,
    monte_carlo_dd,
    subperiod_slice,
    summarize_trades,
    yearly_breakdown,
)

OUT_DIR = Path("reports/nq_vol_algo")


def verify_causality(sessions, yardsticks, cfg: StrategyConfig) -> None:
    """Assert strict zero look-ahead both cross-day and intra-day."""
    # 1. Cross-day causality: truncate at 500 sessions vs full
    cutoff_idx = 500
    cutoff_date = sessions[cutoff_idx - 1].date
    s_short = sessions[:cutoff_idx]
    y_short = precompute_yardsticks(s_short)
    tr_short, _ = run_backtest(s_short, y_short, cfg)
    tr_full, _ = run_backtest(sessions, yardsticks, cfg)
    tr_full_cut = [t for t in tr_full if t.date <= cutoff_date]
    assert len(tr_short) == len(tr_full_cut), f"Cross-day causality fail: {len(tr_short)} vs {len(tr_full_cut)}"
    for a, b in zip(tr_short, tr_full_cut):
        assert a.date == b.date and a.entry_min == b.entry_min and a.exit_min == b.exit_min
        assert math.isclose(a.net_pnl, b.net_pnl, rel_tol=1e-12, abs_tol=1e-12)

    # 2. Intra-day causality: perturb bars after minute 100 on session 300; signals <= 100 must be identical
    test_idx = 300
    orig_s = sessions[test_idx]
    pert_s = copy.deepcopy(orig_s)
    pert_s.open_arr[101:] *= 1.25
    pert_s.high_arr[101:] *= 1.25
    pert_s.low_arr[101:] *= 1.25
    pert_s.close_arr[101:] *= 1.25
    sig_o = compute_day_signals(orig_s, yardsticks[test_idx], cfg)
    sig_p = compute_day_signals(pert_s, yardsticks[test_idx], cfg)
    for arr_o, arr_p in zip(sig_o, sig_p):
        assert np.allclose(arr_o[:101], arr_p[:101], rtol=0, atol=0), "Intra-day causality leak!"
    print("[CAUSALITY] PASS: zero cross-day and intra-day look-ahead verified.")


def base_cfg(symbol: str = "QQQ", **overrides) -> StrategyConfig:
    """Author reproduction baseline (clock_end + qualified_adds_only=True, 0.5bp RT fractional)."""
    kwargs: dict[str, Any] = dict(
        symbol=symbol,
        look_convention="clock_end",
        sizing_mode="fractional",
        cost_mode="bps_rt",
        cost_bps_rt=0.5,
        qualified_adds_only=True,
    )
    kwargs.update(overrides)
    return StrategyConfig(**kwargs)


def run_task_a(sessions, yard) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("TASK A: REPRODUCTION (QQQ SIP 1m proxy, 2016-2026 vs Author NQ)")
    print("=" * 78)

    # Fractional (0.5 bp RT) and Whole MNQ-equiv ($1.22 RT/MNQ)
    cfg_frac = base_cfg("QQQ", sizing_mode="fractional", cost_mode="bps_rt", cost_bps_rt=0.5)
    cfg_whole = base_cfg("QQQ", sizing_mode="whole_mnq", cost_mode="mnq_fixed", mnq_rt_usd=1.22)
    cfg_all_adds = base_cfg("QQQ", qualified_adds_only=False)
    cfg_bar_start = base_cfg("QQQ", look_convention="bar_start")

    # Author date cutoffs: 2024 ends Dec 13, 2026 ends Dec 21
    tr_f, dp_f = run_backtest(sessions, yard, cfg_frac)
    tr_w, dp_w = run_backtest(sessions, yard, cfg_whole)
    tr_aa, dp_aa = run_backtest(sessions, yard, cfg_all_adds)
    tr_bs, dp_bs = run_backtest(sessions, yard, cfg_bar_start)

    # Also check exact cutoff dates for 2024 (<= Dec 13) and 2026 (<= Dec 21)
    tr_f_cut = [t for t in tr_f if not (t.date.year == 2024 and t.date > dt.date(2024, 12, 13)) and not (t.date.year == 2026 and t.date > dt.date(2026, 12, 21))]
    dp_f_cut = dp_f[[not (d.year == 2024 and d > dt.date(2024, 12, 13)) and not (d.year == 2026 and d > dt.date(2026, 12, 21)) for d in dp_f.index]]
    tr_w_cut = [t for t in tr_w if not (t.date.year == 2024 and t.date > dt.date(2024, 12, 13)) and not (t.date.year == 2026 and t.date > dt.date(2026, 12, 21))]
    dp_w_cut = dp_w[[not (d.year == 2024 and d > dt.date(2024, 12, 13)) and not (d.year == 2026 and d > dt.date(2026, 12, 21)) for d in dp_w.index]]

    yb_f = yearly_breakdown(tr_f_cut, dp_f_cut)
    yb_w = yearly_breakdown(tr_w_cut, dp_w_cut)

    rows = []
    print(f"{'Year':<5} {'FracPnL':>9} {'AuthF':>8} {'Diff%':>7} {'FrPF':>5} {'AuPF':>5} | {'WhlPnL':>8} {'AuthW':>8} {'WhPF':>5} {'AuWP':>5} | {'Tr':>4} {'Win%':>5} {'Avg$':>6} {'DD$':>6}")
    for yr in range(2016, 2027):
        rf, rw = yb_f[yr], yb_w[yr]
        au = AUTHOR_YEARLY[yr]
        diff_f = (rf["total_pnl"] - au["frac_pnl"]) / abs(au["frac_pnl"]) * 100.0
        flag = "*" if abs(diff_f) > 2.0 else " "
        print(
            f"{yr:<5} {rf['total_pnl']:+9.0f} {au['frac_pnl']:+8.0f} {diff_f:+6.1f}%{flag} {rf['pf']:5.2f} {au['frac_pf']:5.2f} | "
            f"{rw['total_pnl']:+8.0f} {au['whole_pnl']:+8.0f} {rw['pf']:5.2f} {au['whole_pf']:5.2f} | "
            f"{rf['trades']:4d} {rf['win_rate']:4.1f}% {rf['avg_trade']:+6.1f} {rf['max_dd']:6.0f}"
        )
        rows.append({
            "year": yr,
            "frac_pnl": rf["total_pnl"],
            "auth_frac_pnl": au["frac_pnl"],
            "diff_frac_pct": diff_f,
            "frac_pf": rf["pf"],
            "auth_frac_pf": au["frac_pf"],
            "whole_pnl": rw["total_pnl"],
            "auth_whole_pnl": au["whole_pnl"],
            "whole_pf": rw["pf"],
            "auth_whole_pf": au["whole_pf"],
            "trades": rf["trades"],
            "win_rate": rf["win_rate"],
            "avg_trade": rf["avg_trade"],
            "max_dd": rf["max_dd"],
        })

    s16_24 = subperiod_slice(tr_f_cut, dp_f_cut, 2016, 2024)
    s25_26 = subperiod_slice(tr_f_cut, dp_f_cut, 2025, 2026)
    s16_24_aa = subperiod_slice(tr_aa, dp_aa, 2016, 2024)
    s16_24_bs = subperiod_slice(tr_bs, dp_bs, 2016, 2024)

    print(f"\nBehavior 2016-24 (QQQ frac) vs Author (NQ 2014-24):")
    print(f"  tr/wk: {s16_24['trades_per_wk']:.2f} vs 6.7 | win%: {s16_24['win_rate']:.1f}% vs 32% | avgW/L: {s16_24['avg_win']:+.0f}/{s16_24['avg_loss']:+.0f} vs +546/-181")
    print(f"  avgTr: {s16_24['avg_trade']:+.1f} vs +48 | maxDD: ${s16_24['max_dd']:,.0f} (trade DD ${s16_24['max_dd_trade']:,.0f}) vs $7,792 | medHold: {s16_24['median_hold']:.0f}m vs 80m")
    ex = s16_24["exit_pcts"]
    print(f"  exits R/E/S: {ex['reading']:.1f}/{ex['eod']:.1f}/{ex['stop']:.1f}% vs 59/31/9% | L/S PnL: {s16_24['long_pnl']:+,.0f} / {s16_24['short_pnl']:+,.0f}")
    print(f"Behavior 2025-26 (QQQ frac, to Dec 21 2026) vs Author (NQ 2025-26):")
    ex2 = s25_26["exit_pcts"]
    print(f"  tr/wk: {s25_26['trades_per_wk']:.2f} vs 6.5 | win%: {s25_26['win_rate']:.1f}% vs 32% | avgW/L: {s25_26['avg_win']:+.0f}/{s25_26['avg_loss']:+.0f} vs +392/-173")
    print(f"  avgTr: {s25_26['avg_trade']:+.1f} vs +6 | maxDD: ${s25_26['max_dd']:,.0f} (trade DD ${s25_26['max_dd_trade']:,.0f}) vs $5,848 | exits R/E/S: {ex2['reading']:.1f}/{ex2['eod']:.1f}/{ex2['stop']:.1f}% vs 58/33/9%")
    print(f"Sensitivity of implementation assumptions (2016-24 PnL / PF / Stop%):")
    print(f"  Baseline (clock_end + qual_add): ${s16_24['total_pnl']:+,.0f} / PF {s16_24['pf']:.2f} / Stop {ex['stop']:.1f}%")
    print(f"  all_adds (add even when reading<0): ${s16_24_aa['total_pnl']:+,.0f} / PF {s16_24_aa['pf']:.2f} / Stop {s16_24_aa['exit_pcts']['stop']:.1f}%")
    print(f"  bar_start (look on :45 close -> :46 open): ${s16_24_bs['total_pnl']:+,.0f} / PF {s16_24_bs['pf']:.2f} / Stop {s16_24_bs['exit_pcts']['stop']:.1f}%")

    return {
        "yearly": rows,
        "behavior_16_24": s16_24,
        "behavior_25_26": s25_26,
        "baseline_trades": tr_f,
        "baseline_daily": dp_f,
    }


def run_task_b(sessions, yard, base_tr, base_dp) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("TASK B: STRESS TESTS & SUBPERIOD DIAGNOSTICS (NO PARAMETER CHANGES)")
    print("=" * 78)

    stress_specs = [
        ("Baseline (0.5bp RT, 0 slip, 0 lat)", base_cfg("QQQ")),
        ("Slippage +1 tick/fill (NQ-equiv)", base_cfg("QQQ", slippage_ticks=1.0)),
        ("Slippage +2 ticks/fill (NQ-equiv)", base_cfg("QQQ", slippage_ticks=2.0)),
        ("Spread +0.5 bp/side (1.5bp RT tot)", base_cfg("QQQ", slippage_bps_side=0.5)),
        ("Spread +1.0 bp/side (2.5bp RT tot)", base_cfg("QQQ", slippage_bps_side=1.0)),
        ("ETF realistic (2.0 bp/side = 4.5bp RT)", base_cfg("QQQ", slippage_bps_side=2.0)),
        ("Costs x2 (1.0 bp RT)", base_cfg("QQQ", cost_mult=2.0)),
        ("Latency +1 min signal delay", base_cfg("QQQ", latency_minutes=1)),
        ("Combined futures: 2x cost + 1 tick", base_cfg("QQQ", cost_mult=2.0, slippage_ticks=1.0)),
        ("Combined futures: 1 tick + 1m lat", base_cfg("QQQ", slippage_ticks=1.0, latency_minutes=1)),
        ("Whole MNQ $1.22 RT", base_cfg("QQQ", sizing_mode="whole_mnq", cost_mode="mnq_fixed", mnq_rt_usd=1.22)),
        ("Whole MNQ 2x cost ($2.44) + 1 tick", base_cfg("QQQ", sizing_mode="whole_mnq", cost_mode="mnq_fixed", mnq_rt_usd=1.22, cost_mult=2.0, slippage_ticks=1.0)),
    ]

    stress_rows = []
    print(f"{'Scenario':<38} | {'16-24 PnL':>9} {'PF':>5} {'AvgR':>6} {'Shrp':>5} {'DD':>6} | {'25-26 PnL':>9} {'PF':>5} {'Avg$':>6} {'AvgR':>6} {'Shrp':>5} {'t':>5}")
    for name, cfg in stress_specs:
        tr, dp = run_backtest(sessions, yard, cfg)
        s1 = subperiod_slice(tr, dp, 2016, 2024)
        s2 = subperiod_slice(tr, dp, 2025, 2026)
        print(
            f"{name:<38} | {s1['total_pnl']:+9.0f} {s1['pf']:5.2f} {s1['avg_trade_r']:+6.3f} {s1['sharpe']:5.2f} {s1['max_dd']:6.0f} | "
            f"{s2['total_pnl']:+9.0f} {s2['pf']:5.2f} {s2['avg_trade']:+6.1f} {s2['avg_trade_r']:+6.3f} {s2['sharpe']:5.2f} {s2['t_stat']:+5.2f}"
        )
        stress_rows.append({"scenario": name, "s16_24": s1, "s25_26": s2})

    # Subperiods on baseline
    print("\nSubperiods (Baseline QQQ fractional 0.5bp):")
    subperiods = {}
    print(f"{'Period':<14} {'PnL':>9} {'PF':>5} {'Tr':>5} {'Avg$':>6} {'AvgR':>6} {'Shrp':>5} {'MaxDD':>6} {'%Days':>6} {'Long$':>9} {'Short$':>9}")
    for lbl, y1, y2 in [("2016-2019", 2016, 2019), ("2020-2024", 2020, 2024), ("2025-2026 OOS", 2025, 2026), ("2016-2024 Dev", 2016, 2024), ("2016-2026 All", 2016, 2026)]:
        s = subperiod_slice(base_tr, base_dp, y1, y2)
        subperiods[lbl] = s
        print(
            f"{lbl:<14} {s['total_pnl']:+9.0f} {s['pf']:5.2f} {s['trades']:5d} {s['avg_trade']:+6.1f} {s['avg_trade_r']:+6.3f} "
            f"{s['sharpe']:5.2f} {s['max_dd']:6.0f} {s['pct_days_traded']:5.1f}% {s['long_pnl']:+9.0f} {s['short_pnl']:+9.0f}"
        )

    # 2025-26 statistical significance (baseline + 1-tick + 2x cost)
    oos_tests = {}
    print("\n2025-2026 OOS Statistical Significance (H0: avg trade <= 0):")
    for lbl, cfg in [
        ("Baseline (0.5bp RT)", base_cfg("QQQ")),
        ("Author cutoff (to Dec 21 2026)", base_cfg("QQQ")),
        ("2025 only", base_cfg("QQQ")),
        ("2026 only", base_cfg("QQQ")),
        ("Futures stress (2x cost + 1 tick)", base_cfg("QQQ", cost_mult=2.0, slippage_ticks=1.0)),
        ("ETF realistic (2bp/side)", base_cfg("QQQ", slippage_bps_side=2.0)),
    ]:
        tr, dp = run_backtest(sessions, yard, cfg)
        if lbl == "Author cutoff (to Dec 21 2026)":
            tr_sub = [t for t in tr if dt.date(2025, 1, 1) <= t.date <= dt.date(2026, 12, 21)]
        elif lbl == "2025 only":
            tr_sub = [t for t in tr if t.date.year == 2025]
        elif lbl == "2026 only":
            tr_sub = [t for t in tr if t.date.year == 2026]
        else:
            tr_sub = [t for t in tr if t.date.year >= 2025]
        pnls = np.array([t.net_pnl for t in tr_sub], dtype=np.float64)
        bt = bootstrap_mean_test(pnls)
        sd = float(np.std(pnls, ddof=1))
        t_st = float(pnls.mean() / (sd / math.sqrt(len(pnls)))) if sd > 0 else 0.0
        oos_tests[lbl] = {"n": len(pnls), "mean": bt["mean"], "t_stat": t_st, "ci_lo": bt["ci_lo"], "ci_hi": bt["ci_hi"], "p_one_sided": bt["p_one_sided"]}
        print(f"  {lbl:<34} n={len(pnls):3d} avg={bt['mean']:+6.2f} t={t_st:+5.2f} 95%CI=[{bt['ci_lo']:+6.1f}, {bt['ci_hi']:+6.1f}] p(1-sided)={bt['p_one_sided']:.4f}")

    # Bucket breakdowns (2016-24 vs 2025-26)
    bd_dev = bucket_breakdowns([t for t in base_tr if 2016 <= t.date.year <= 2024])
    bd_oos = bucket_breakdowns([t for t in base_tr if t.date.year >= 2025])
    for key in ("by_hour", "by_risk", "by_reading"):
        print(f"\nBreakdown {key} (Dev 2016-24 | OOS 2025-26):")
        oos_map = {r["bucket"]: r for r in bd_oos[key]}
        for r in bd_dev[key]:
            o = oos_map.get(r["bucket"], {"trades": 0, "avg_trade": 0.0, "pf": 0.0, "total_pnl": 0.0})
            print(
                f"  {r['bucket']:<12} Dev: n={r['trades']:4d} PnL={r['total_pnl']:+8.0f} avg={r['avg_trade']:+6.1f} PF={r['pf']:4.2f} | "
                f"OOS: n={o['trades']:3d} PnL={o['total_pnl']:+7.0f} avg={o['avg_trade']:+6.1f} PF={o['pf']:4.2f}"
            )

    return {"stress": stress_rows, "subperiods": subperiods, "oos_tests": oos_tests, "breakdowns_dev": bd_dev, "breakdowns_oos": bd_oos}


def run_task_c(sessions, yard, base_tr, base_dp) -> list[dict[str, Any]]:
    print("\n" + "=" * 78)
    print("TASK C: SINGLE-FACTOR ABLATIONS (2016-2024 Dev & 2025-2026 OOS)")
    print("=" * 78)

    s_base_dev = subperiod_slice(base_tr, base_dp, 2016, 2024)
    s_base_oos = subperiod_slice(base_tr, base_dp, 2025, 2026)
    print(f"Baseline MFE capture (>=1R trades): Dev n={s_base_dev['mfe_ge_1r_count']}, >50% giveback={s_base_dev['giveback_50_share']:.1f}%, avg capture={s_base_dev['avg_mfe_capture_1r']:.1f}%")
    print(f"Baseline MFE capture (>=1R trades): OOS n={s_base_oos['mfe_ge_1r_count']}, >50% giveback={s_base_oos['giveback_50_share']:.1f}%, avg capture={s_base_oos['avg_mfe_capture_1r']:.1f}%\n")

    ablations = [
        ("00. Baseline (Original)", base_cfg("QQQ")),
        ("01. Drop Past", base_cfg("QQQ", use_past=False)),
        ("02. Drop Hour", base_cfg("QQQ", use_hour=False)),
        ("03. Drop Gap", base_cfg("QQQ", use_gap=False)),
        ("04. Drop Last", base_cfg("QQQ", use_last=False)),
        ("05a. Past-only (fixed reading_div)", base_cfg("QQQ", use_hour=False, use_gap=False, use_last=False)),
        ("05b. Past-only (reading_div=1.0)", base_cfg("QQQ", use_hour=False, use_gap=False, use_last=False, reading_div=1.0)),
        ("06. No adds", base_cfg("QQQ", allow_adds=False)),
        ("07. No 1/risk scaling", base_cfg("QQQ", use_risk_scaling=False)),
        ("08a. Fixed sizing (2/3 full, no 1/rk)", base_cfg("QQQ", fixed_reading_frac=2.0 / 3.0, use_risk_scaling=False, allow_adds=False)),
        ("08b. Fixed sizing (1.0 full, no 1/rk)", base_cfg("QQQ", fixed_reading_frac=1.0, use_risk_scaling=False, allow_adds=False)),
        ("09a. Exit: Reading only (no $500 stop)", base_cfg("QQQ", use_stop_exit=False)),
        ("09b. Exit: EOD only (no read, no stop)", base_cfg("QQQ", use_reading_exit=False, use_stop_exit=False)),
        ("09c. Exit: +Trailing 1R giveback", base_cfg("QQQ", trailing_giveback_r=1.0)),
        ("09d. Exit: +Profit target 1R", base_cfg("QQQ", profit_target_r=1.0)),
        ("09e. Exit: +Profit target 2R", base_cfg("QQQ", profit_target_r=2.0)),
        ("10a. Entry reading >= 0.5", base_cfg("QQQ", entry_reading_min=0.5)),
        ("10b. Entry reading >= 1.0", base_cfg("QQQ", entry_reading_min=1.0)),
    ]

    rows = []
    print(f"{'Ablation':<39} | {'16-24 PnL':>9} {'PF':>5} {'Tr':>4} {'Avg$':>6} {'Shrp':>5} {'DD':>6} | {'25-26 PnL':>9} {'PF':>5} {'Tr':>4} {'Avg$':>6} {'Shrp':>5}")
    for name, cfg in ablations:
        tr, dp = run_backtest(sessions, yard, cfg)
        s1 = subperiod_slice(tr, dp, 2016, 2024)
        s2 = subperiod_slice(tr, dp, 2025, 2026)
        print(
            f"{name:<39} | {s1['total_pnl']:+9.0f} {s1['pf']:5.2f} {s1['trades']:4d} {s1['avg_trade']:+6.1f} {s1['sharpe']:5.2f} {s1['max_dd']:6.0f} | "
            f"{s2['total_pnl']:+9.0f} {s2['pf']:5.2f} {s2['trades']:4d} {s2['avg_trade']:+6.1f} {s2['sharpe']:5.2f}"
        )
        rows.append({"name": name, "s16_24": s1, "s25_26": s2})
    return rows


def run_task_d(all_sessions: dict[str, list], all_yards: dict[str, dict]) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("TASK D: PRINCIPLED IMPROVEMENTS (9 PRE-STATED HYPOTHESES, DEV=16-24, OOS=25-26)")
    print("=" * 78)

    sess_q, yard_q = all_sessions["QQQ"], all_yards["QQQ"]

    # H8: Walk-forward 3-year rolling constant fit (causal: fit [yr-3..yr-1] -> trade yr; 2016-18 uses author defaults)
    wf_consts: dict[int, dict[str, float]] = {}
    for yr in range(2019, 2027):
        wf_consts[yr] = fit_constants(
            sess_q, yard_q, dt.date(yr - 3, 1, 1), dt.date(yr - 1, 12, 31), look_convention="clock_end"
        )
    print("Walk-forward fitted constants (sample years):")
    for yr in (2019, 2022, 2025, 2026):
        c = wf_consts[yr]
        print(f"  {yr} (fit {yr-3}-{yr-1}): past={c['past_div']:.3f} hour={c['hour_div']:.3f} gap={c['gap_div']:.3f} last={c['last_div']:.3f} read={c['reading_div']:.3f} risk={c['risk_div']:.5f}")
    print(f"  Author static:       past={DEFAULT_CONSTANTS['past_div']:.3f} hour={DEFAULT_CONSTANTS['hour_div']:.3f} gap={DEFAULT_CONSTANTS['gap_div']:.3f} last={DEFAULT_CONSTANTS['last_div']:.3f} read={DEFAULT_CONSTANTS['reading_div']:.3f} risk={DEFAULT_CONSTANTS['risk_div']:.5f}\n")

    hypotheses = [
        ("Base: Original QQQ", base_cfg("QQQ"), "Reference baseline"),
        ("H1: Skip high risk (> 1.8)", base_cfg("QQQ", max_risk=1.8), "Avoid headline vol whipsaws"),
        ("H2: Skip low risk (< 0.65)", base_cfg("QQQ", min_risk=0.65), "Avoid 1/risk oversizing on dead tape"),
        ("H3: Morning/midday only (<=13:00)", base_cfg("QQQ", last_entry_minute_idx=210), "Avoid short-runway late entries"),
        ("H4: Skip open noise (>=10:00)", base_cfg("QQQ", first_entry_minute_idx=30), "Avoid 09:45-09:55 open whipsaws"),
        ("H5: Session VWAP trend filter", base_cfg("QQQ", vwap_trend_filter=True), "Require institutional VWAP alignment"),
        ("H6: 15m OR breakout confirmation", base_cfg("QQQ", or_breakout_filter=True), "Avoid entries trapped in opening range"),
        ("H7: MFE>=1.5R -> 50% giveback exit", base_cfg("QQQ", mfe_giveback_trigger_r=1.5, mfe_giveback_pct=0.50), "Cut peak-profit giveback on big winners"),
        ("H8: Walk-forward 3y rolling refit", base_cfg("QQQ", constants_by_year=wf_consts), "Adapt divisors to post-2020 vol drift"),
    ]

    imp_rows = []
    dev_sharpes_for_dsr = []
    print(f"{'Hypothesis':<36} | {'16-24 PnL':>9} {'PF':>5} {'Tr':>4} {'AvgR':>6} {'Shrp':>5} {'DD':>6} | {'25-26 PnL':>9} {'PF':>5} {'Tr':>4} {'AvgR':>6} {'Shrp':>5} {'DD':>6}")
    for name, cfg, hyp in hypotheses:
        tr, dp = run_backtest(sess_q, yard_q, cfg)
        s1 = subperiod_slice(tr, dp, 2016, 2024)
        s2 = subperiod_slice(tr, dp, 2025, 2026)
        # Note: for H8, compare 2019-2024 too since 2016-18 uses defaults
        dev_d = dp[[2016 <= d.year <= 2024 for d in dp.index]]
        sd_d = float(dev_d.std(ddof=1))
        if sd_d > 0:
            dev_sharpes_for_dsr.append(float(dev_d.mean() / sd_d))
        print(
            f"{name:<36} | {s1['total_pnl']:+9.0f} {s1['pf']:5.2f} {s1['trades']:4d} {s1['avg_trade_r']:+6.3f} {s1['sharpe']:5.2f} {s1['max_dd']:6.0f} | "
            f"{s2['total_pnl']:+9.0f} {s2['pf']:5.2f} {s2['trades']:4d} {s2['avg_trade_r']:+6.3f} {s2['sharpe']:5.2f} {s2['max_dd']:6.0f}"
        )
        imp_rows.append({"name": name, "hypothesis": hyp, "s16_24": s1, "s25_26": s2, "trades": tr, "daily": dp})

    # H9: Cross-index diversification (QQQ, SPY, DIA, IWM + Equal-risk 4-index portfolio)
    print("\nH9: Cross-Index Portability & 4-Index Portfolio (Exact Original Rules, 0.5bp RT):")
    idx_results = {}
    daily_series_map = {}
    all_port_trades = []
    print(f"{'Symbol':<18} | {'16-24 PnL':>9} {'PF':>5} {'Tr':>4} {'Avg$':>6} {'Shrp':>5} {'DD':>6} | {'25-26 PnL':>9} {'PF':>5} {'Tr':>4} {'Avg$':>6} {'Shrp':>5} {'DD':>6}")
    for sym in ("QQQ", "SPY", "DIA", "IWM"):
        cfg_s = base_cfg(sym)
        tr_s, dp_s = run_backtest(all_sessions[sym], all_yards[sym], cfg_s)
        s1 = subperiod_slice(tr_s, dp_s, 2016, 2024)
        s2 = subperiod_slice(tr_s, dp_s, 2025, 2026)
        idx_results[sym] = {"s16_24": s1, "s25_26": s2, "trades": tr_s, "daily": dp_s}
        daily_series_map[sym] = dp_s
        all_port_trades.extend(tr_s)
        print(
            f"{sym:<18} | {s1['total_pnl']:+9.0f} {s1['pf']:5.2f} {s1['trades']:4d} {s1['avg_trade']:+6.1f} {s1['sharpe']:5.2f} {s1['max_dd']:6.0f} | "
            f"{s2['total_pnl']:+9.0f} {s2['pf']:5.2f} {s2['trades']:4d} {s2['avg_trade']:+6.1f} {s2['sharpe']:5.2f} {s2['max_dd']:6.0f}"
        )

    # Equal-risk 4-index portfolio (each sleeve scaled 0.25x so total risk budget = $500 1R, OR 1x each = $2,000 combined)
    df_daily = pd.DataFrame(daily_series_map).fillna(0.0).sort_index()
    port_daily_1r = df_daily.mean(axis=1)  # 0.25x each sleeve -> same $500 risk unit as single index!
    # Scale trades by 0.25 for 1R-comparable portfolio metrics
    port_trades_1r = []
    for t in sorted(all_port_trades, key=lambda x: (x.date, x.entry_min)):
        t_c = copy.copy(t)
        t_c.gross_pnl *= 0.25
        t_c.costs *= 0.25
        t_c.net_pnl *= 0.25
        port_trades_1r.append(t_c)
    p1 = subperiod_slice(port_trades_1r, port_daily_1r, 2016, 2024, risk_unit_usd=500.0)
    p2 = subperiod_slice(port_trades_1r, port_daily_1r, 2025, 2026, risk_unit_usd=500.0)
    print(
        f"{'4-Idx Port (1R eq)':<18} | {p1['total_pnl']:+9.0f} {p1['pf']:5.2f} {p1['trades']:4d} {p1['avg_trade']:+6.1f} {p1['sharpe']:5.2f} {p1['max_dd']:6.0f} | "
        f"{p2['total_pnl']:+9.0f} {p2['pf']:5.2f} {p2['trades']:4d} {p2['avg_trade']:+6.1f} {p2['sharpe']:5.2f} {p2['max_dd']:6.0f}"
    )
    corr_dev = df_daily[[2016 <= d.year <= 2024 for d in df_daily.index]].corr()
    print("\nDaily PnL Correlation Matrix (2016-2024):")
    print(corr_dev.round(3).to_string())

    # Also test 4-Index Portfolio under realistic costs (futures: 2x cost + 1 tick, and ETF: 2bp/side)
    print("\n4-Index Portfolio (1R-scaled) under Cost Stress:")
    port_stress = {}
    for slbl, extra_kw in [
        ("Futures stress (2x cost + 1 tick)", dict(cost_mult=2.0, slippage_ticks=1.0)),
        ("ETF realistic (1bp/side = 2.5bp RT)", dict(slippage_bps_side=1.0)),
        ("ETF harsh (2bp/side = 4.5bp RT)", dict(slippage_bps_side=2.0)),
    ]:
        d_map, t_all = {}, []
        for sym in ("QQQ", "SPY", "DIA", "IWM"):
            tr_s, dp_s = run_backtest(all_sessions[sym], all_yards[sym], base_cfg(sym, **extra_kw))
            d_map[sym] = dp_s
            for t in tr_s:
                tc = copy.copy(t)
                tc.net_pnl *= 0.25
                t_all.append(tc)
        pd_s = pd.DataFrame(d_map).fillna(0.0).mean(axis=1).sort_index()
        s1 = subperiod_slice(t_all, pd_s, 2016, 2024)
        s2 = subperiod_slice(t_all, pd_s, 2025, 2026)
        port_stress[slbl] = {"s16_24": s1, "s25_26": s2}
        print(f"  {slbl:<36} | Dev: PnL={s1['total_pnl']:+8.0f} PF={s1['pf']:.2f} Shrp={s1['sharpe']:.2f} DD={s1['max_dd']:5.0f} | OOS: PnL={s2['total_pnl']:+7.0f} PF={s2['pf']:.2f} Shrp={s2['sharpe']:.2f} DD={s2['max_dd']:5.0f}")

    return {
        "hypotheses": imp_rows,
        "indices": idx_results,
        "portfolio_1r": {"s16_24": p1, "s25_26": p2, "daily": port_daily_1r, "trades": port_trades_1r, "corr": corr_dev.to_dict()},
        "portfolio_stress": port_stress,
        "dev_sharpes": dev_sharpes_for_dsr,
    }


def run_task_e(all_sessions, all_yards, task_d_out, total_variants_tested: int) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print(f"TASK E: VALIDATION (Parameter Sensitivity +/-20%, Monte Carlo DD, DSR n={total_variants_tested})")
    print("=" * 78)

    sess_q, yard_q = all_sessions["QQQ"], all_yards["QQQ"]

    # Pick best Dev survivor from H1-H8 (strictly selected on 2016-2024 Dev Sharpe/PF, NOT OOS!)
    cands = [r for r in task_d_out["hypotheses"] if r["name"] != "Base: Original QQQ"]
    base_dev_shrp = task_d_out["hypotheses"][0]["s16_24"]["sharpe"]
    best_single = max(cands, key=lambda r: r["s16_24"]["sharpe"])
    print(f"Best Dev (2016-24) single-QQQ candidate: {best_single['name']} (Dev Sharpe {best_single['s16_24']['sharpe']:.2f} vs Base {base_dev_shrp:.2f})")

    # 1. Parameter sensitivity +/-20% on every constant (Baseline QQQ)
    params = ["past_div", "hour_div", "gap_div", "last_div", "reading_div", "risk_div", "exit_offset"]
    sens_rows = []
    print("\nParameter Sensitivity (+/-20% on Baseline QQQ constants):")
    print(f"{'Param':<14} | {'-20% DevPnL':>11} {'PF':>5} {'Shrp':>5} {'OOSPnL':>8} {'OPF':>5} | {'+20% DevPnL':>11} {'PF':>5} {'Shrp':>5} {'OOSPnL':>8} {'OPF':>5}")
    all_pos_dev = 0
    for p in params:
        v0 = DEFAULT_CONSTANTS[p]
        tr_lo, dp_lo = run_backtest(sess_q, yard_q, base_cfg("QQQ", **{p: v0 * 0.8}))
        tr_hi, dp_hi = run_backtest(sess_q, yard_q, base_cfg("QQQ", **{p: v0 * 1.2}))
        s_lo_1, s_lo_2 = subperiod_slice(tr_lo, dp_lo, 2016, 2024), subperiod_slice(tr_lo, dp_lo, 2025, 2026)
        s_hi_1, s_hi_2 = subperiod_slice(tr_hi, dp_hi, 2016, 2024), subperiod_slice(tr_hi, dp_hi, 2025, 2026)
        all_pos_dev += int(s_lo_1["total_pnl"] > 0) + int(s_hi_1["total_pnl"] > 0)
        print(
            f"{p:<14} | {s_lo_1['total_pnl']:+11.0f} {s_lo_1['pf']:5.2f} {s_lo_1['sharpe']:5.2f} {s_lo_2['total_pnl']:+8.0f} {s_lo_2['pf']:5.2f} | "
            f"{s_hi_1['total_pnl']:+11.0f} {s_hi_1['pf']:5.2f} {s_hi_1['sharpe']:5.2f} {s_hi_2['total_pnl']:+8.0f} {s_hi_2['pf']:5.2f}"
        )
        sens_rows.append({"param": p, "minus20_dev": s_lo_1, "minus20_oos": s_lo_2, "plus20_dev": s_hi_1, "plus20_oos": s_hi_2})
    print(f"Positive Dev neighbours: {all_pos_dev}/{len(params)*2}")

    # 2. 5-fold chronological Sharpe + Monte Carlo DD + DSR for:
    #    (a) Original QQQ baseline
    #    (b) Best Dev single-QQQ survivor
    #    (c) 4-Index Equal-Risk Portfolio (Original Rules)
    val_targets = [
        ("Original QQQ (0.5bp RT)", task_d_out["hypotheses"][0]["trades"], task_d_out["hypotheses"][0]["daily"]),
        (f"Best Dev QQQ ({best_single['name']})", best_single["trades"], best_single["daily"]),
        ("4-Index Portfolio (1R eq, 0.5bp RT)", task_d_out["portfolio_1r"]["trades"], task_d_out["portfolio_1r"]["daily"]),
    ]

    val_out = {}
    print("\nWalk-Forward Folds, Monte Carlo DD (5,000 sims), and Deflated Sharpe Ratio:")
    for label, tr, dp in val_targets:
        dev_dp = dp[[2016 <= d.year <= 2024 for d in dp.index]]
        oos_dp = dp[[d.year >= 2025 for d in dp.index]]
        dev_tr_pnls = np.array([t.net_pnl for t in tr if 2016 <= t.date.year <= 2024])
        all_tr_pnls = np.array([t.net_pnl for t in tr])

        # 5-fold Dev Sharpes
        blocks = np.array_split(dev_dp.to_numpy(dtype=float), 5)
        folds = [round(float(math.sqrt(252) * b.mean() / b.std(ddof=1)), 2) if b.std(ddof=1) > 0 else 0.0 for b in blocks]

        mc_dev = monte_carlo_dd(dev_tr_pnls, n_sims=5000, seed=42)
        mc_all = monte_carlo_dd(all_tr_pnls, n_sims=5000, seed=42)

        # DSR using null variance 1/T AND empirical trial variance
        dsr_dev_null = deflated_sharpe_ratio(dev_dp, n_trials=total_variants_tested)
        dsr_oos_1 = deflated_sharpe_ratio(oos_dp, n_trials=1)
        dsr_oos_n = deflated_sharpe_ratio(oos_dp, n_trials=total_variants_tested)
        dsr_all_n = deflated_sharpe_ratio(dp, n_trials=total_variants_tested)

        print(f"\n  [{label}]")
        print(f"    5-Fold Dev Sharpes: {folds} ({sum(f > 0 for f in folds)}/5 positive)")
        print(f"    Monte Carlo Trade-Reshuffle DD (16-24): p50=${mc_dev['p50']:,.0f}, p75=${mc_dev['p75']:,.0f}, p90=${mc_dev['p90']:,.0f}, p95=${mc_dev['p95']:,.0f}, p99=${mc_dev['p99']:,.0f}")
        print(f"    Monte Carlo Trade-Reshuffle DD (16-26): p50=${mc_all['p50']:,.0f}, p75=${mc_all['p75']:,.0f}, p90=${mc_all['p90']:,.0f}, p95=${mc_all['p95']:,.0f}, p99=${mc_all['p99']:,.0f}")
        print(f"    DSR (n={total_variants_tested} trials): Dev={dsr_dev_null:.4f} | All={dsr_all_n:.4f} | OOS(n=1)={dsr_oos_1:.4f} | OOS(n={total_variants_tested})={dsr_oos_n:.4f}")

        val_out[label] = {
            "folds_dev": folds,
            "mc_dd_dev": mc_dev,
            "mc_dd_all": mc_all,
            "dsr_dev_n": dsr_dev_null,
            "dsr_all_n": dsr_all_n,
            "dsr_oos_1": dsr_oos_1,
            "dsr_oos_n": dsr_oos_n,
        }

    return {"sensitivity": sens_rows, "validation": val_out, "best_dev_single": best_single["name"]}


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_sessions = {}
    all_yards = {}
    for sym in ("QQQ", "SPY", "DIA", "IWM"):
        s = load_sessions(sym)
        y = precompute_yardsticks(s)
        all_sessions[sym] = s
        all_yards[sym] = y
        print(f"Loaded {sym}: {len(s)} sessions ({s[0].date}..{s[-1].date})")

    verify_causality(all_sessions["QQQ"], all_yards["QQQ"], base_cfg("QQQ"))

    res_a = run_task_a(all_sessions["QQQ"], all_yards["QQQ"])
    res_b = run_task_b(all_sessions["QQQ"], all_yards["QQQ"], res_a["baseline_trades"], res_a["baseline_daily"])
    res_c = run_task_c(all_sessions["QQQ"], all_yards["QQQ"], res_a["baseline_trades"], res_a["baseline_daily"])
    res_d = run_task_d(all_sessions, all_yards)

    # Total variants count across A (3 assumption checks) + B (12 stress) + C (17 ablations) + D (9 hypotheses + 3 indices + 1 port) = 45
    # For DSR multiple-testing haircut, count distinct strategy variants evaluated (17 ablations + 9 hypotheses + 4 symbols = 30)
    total_variants = 30
    res_e = run_task_e(all_sessions, all_yards, res_d, total_variants_tested=total_variants)

    # Save JSON summary (stripping TradeRecord objects & Series)
    def _clean(obj):
        if isinstance(obj, dict):
            return {str(k): _clean(v) for k, v in obj.items() if k not in ("trades", "daily", "baseline_trades", "baseline_daily")}
        if isinstance(obj, list):
            return [_clean(v) for v in obj]
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj)
        if isinstance(obj, (dt.date, dt.datetime)):
            return obj.isoformat()
        return obj

    payload = _clean({"task_a": res_a, "task_b": res_b, "task_c": res_c, "task_d": res_d, "task_e": res_e})
    (OUT_DIR / "results.json").write_text(json.dumps(payload, indent=2))
    print(f"\nSaved full JSON results -> {OUT_DIR / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
