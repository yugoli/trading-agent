"""Study: Volatility forecasting (HAR-RV + auxiliary vs naive RV20 vs IV30) for VRP/Condor sleeves.

Evaluates Prompt 12 strictly causally on SPY, QQQ, and TSLA (2016-2026) using cached daily bars
and Cboe VIX term history (`data/vix_term_history.csv`), fetching `^VXN` / `TSLA` 1d from Yahoo
only if reachable, with explicit proxy labeling otherwise.

Outputs:
  reports/vol_forecast/report.md
  reports/vol_forecast/results.json
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trader import strategies  # noqa: F401
from trader.backtest import run_backtest, split_locked
from trader.options_condor import backtest_weekly_condor
from trader.strategies.vix_vrp_timing import _aligned_vix_frame
from trader.strategy import REGISTRY, StrategySpec, target_positions
from trader.vol_model import (
    HAR_COLS,
    available_full_cols,
    build_vol_features,
    evaluate_vol_forecasts,
    walk_forward_vol_forecast,
)

CACHE_DIR = Path("data/cache/audit_bars")
VIX_CSV = Path("data/vix_term_history.csv")
OUT_DIR = Path("reports/vol_forecast")
HOLDOUT_START = "2025-01-01"


def _load_daily_close(symbol: str) -> tuple[pd.Series, str]:
    p1d = CACHE_DIR / f"{symbol}_1d_2016-01-01.pkl.gz"
    if p1d.exists():
        df = pd.read_pickle(p1d)
        s = df["Close"].copy()
        s.index = pd.DatetimeIndex(s.index).tz_localize(None).normalize()
        return s[~s.index.duplicated(keep="last")].sort_index(), f"audit_bars/{p1d.name}"
    p5m = CACHE_DIR / f"{symbol}_5m_2020-01-01.pkl.gz"
    if p5m.exists():
        df = pd.read_pickle(p5m)
        s = df["Close"].resample("1D").last().dropna()
        s.index = pd.DatetimeIndex(s.index).tz_localize(None).normalize()
        return s[~s.index.duplicated(keep="last")].sort_index(), f"audit_bars/{p5m.name} (resampled 1d)"
    raise FileNotFoundError(f"no cached bars for {symbol}")


def _load_daily_ohlcv(symbol: str) -> pd.DataFrame:
    p1d = CACHE_DIR / f"{symbol}_1d_2016-01-01.pkl.gz"
    df = pd.read_pickle(p1d)
    df.attrs["symbol"] = symbol
    df.attrs["session"] = "rth"
    return df


def _load_vix_term() -> pd.DataFrame:
    vdf = pd.read_csv(VIX_CSV, parse_dates=["date"])
    vdf = vdf.set_index("date").sort_index()
    vdf = vdf[~vdf.index.duplicated(keep="last")]
    return vdf


def _try_fetch_vxn(start: str = "2016-01-01") -> pd.Series | None:
    try:
        import yfinance as yf

        raw = yf.download("^VXN", start=start, progress=False)
        if raw is None or raw.empty:
            return None
        ser = raw["Close"].squeeze().dropna()
        ser.index = pd.DatetimeIndex(ser.index).tz_localize(None).normalize()
        return ser[~ser.index.duplicated(keep="last")].sort_index()
    except Exception:
        return None


def _run_vrp_variant(bars: pd.DataFrame, vix_term: pd.DataFrame, mode: str) -> dict[str, Any]:
    """Compare vix_vrp_timing using naive RV21 vs causal HAR/HAR-Full E[RV10] filter."""
    close = bars["Close"].copy()
    close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
    vf = _aligned_vix_frame(bars)
    iv = (vf["Vix"] / 100.0).to_numpy(dtype=float)
    ratio = vf["Vix3mRatio"].to_numpy(dtype=float)

    if mode == "rv21":
        spec = REGISTRY["vix_vrp_timing"]
        dev_b, ho_b = split_locked(bars, HOLDOUT_START)
        tgt = target_positions(spec, bars)
        d_res = run_backtest(spec, dev_b, cost_bps=2.0, target=tgt.loc[dev_b.index])
        h_res = run_backtest(spec, ho_b, cost_bps=2.0, target=tgt.loc[ho_b.index])
    else:
        feats = build_vol_features(close, vix_term=vix_term)
        cols = HAR_COLS if mode == "har" else available_full_cols(feats)
        fc = walk_forward_vol_forecast(feats, feature_cols=cols)
        fc_arr = fc.reindex(close.index).to_numpy(dtype=float)
        hold = (ratio <= 1.0) & np.isfinite(iv) & np.isfinite(fc_arr) & (iv > fc_arr)
        tgt_s = pd.Series(hold.astype(float), index=bars.index, dtype=float)
        tmp_spec = StrategySpec(f"vrp_{mode}", "study", "1d", lambda b: tgt_s.reindex(b.index).fillna(0.0), edge="study")
        dev_b, ho_b = split_locked(bars, HOLDOUT_START)
        d_res = run_backtest(tmp_spec, dev_b, cost_bps=2.0, target=tgt_s.loc[dev_b.index])
        h_res = run_backtest(tmp_spec, ho_b, cost_bps=2.0, target=tgt_s.loc[ho_b.index])

    return {
        "mode": mode,
        "dev_ret_pct": round(d_res.return_pct, 2),
        "dev_bh_pct": round(d_res.buy_hold_pct, 2),
        "dev_sharpe": round(d_res.sharpe, 2),
        "dev_maxdd_pct": round(d_res.max_drawdown_pct, 2),
        "dev_trades": d_res.trades,
        "ho_ret_pct": round(h_res.return_pct, 2),
        "ho_bh_pct": round(h_res.buy_hold_pct, 2),
        "ho_sharpe": round(h_res.sharpe, 2),
        "ho_maxdd_pct": round(h_res.max_drawdown_pct, 2),
        "ho_trades": h_res.trades,
    }


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(out)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    vix_term = _load_vix_term()
    spy_close, _ = _load_daily_close("SPY")
    vxn_series = _try_fetch_vxn()
    iv_qqq_label = "^VXN (Yahoo)" if vxn_series is not None else "VIX proxy (vix_term_history.csv — offline fallback)"
    vix_pct = vix_term["VIX"].dropna()
    qqq_iv_pct = vxn_series if vxn_series is not None else vix_pct
    vix_3m_ratio = (vix_term["VIX"] / vix_term["VIX3M"]).dropna()

    report_lines: list[str] = [
        "# Volatility Forecasting Study (`E[RV10]` vs `RV20` vs `IV30`) — Prompt 12",
        "",
        f"- Generated: `{dt.date.today().isoformat()}`",
        f"- Holdout split: Dev `<= 2024-12-31`, Locked Holdout `2025-01-01..2026-12-24`",
        f"- Model: strictly causal expanding-window Ridge OLS in log-vol space (`min_train=252`, `refit_every=21`, `horizon=10` embargo, train-only standardization)",
        f"- QQQ IV series: `{iv_qqq_label}` | SPY/TSLA IV series: `VIX` (Cboe `vix_term_history.csv`)",
        "",
    ]

    summary: dict[str, Any] = {"forecasts": {}, "ablation": {}, "condor": {}, "vrp_equity": {}}

    # --- A. Forecast accuracy on SPY, QQQ, TSLA ---
    report_lines.append("## A. Out-of-Sample Forecast Accuracy (Target: Forward 10-Day Realized Vol)")
    report_lines.append("")
    for sym in ("SPY", "QQQ", "TSLA"):
        closes, src = _load_daily_close(sym)
        iv_pct = qqq_iv_pct if sym == "QQQ" else vix_pct
        feats = build_vol_features(
            closes,
            iv30=iv_pct,
            vix_term=vix_term,
            market_closes=None if sym == "SPY" else spy_close,
        )
        full_cols = available_full_cols(feats)
        har_fc = walk_forward_vol_forecast(feats, feature_cols=HAR_COLS)
        full_fc = walk_forward_vol_forecast(feats, feature_cols=full_cols)
        fc_map: dict[str, pd.Series] = {
            "rv20": feats["rv20"],
            "rv22": feats["rv22"],
            "har_rv": har_fc,
            "har_full": full_fc,
        }
        if "iv30" in feats.columns and sym in ("SPY", "QQQ"):
            fc_map["iv30"] = feats["iv30"]
        stats_rv = evaluate_vol_forecasts(feats["target_rv10_fwd"], fc_map, benchmark_key="rv20")
        stats_iv = (
            {r["model"]: r["dm_t_vs_bench"] for r in evaluate_vol_forecasts(feats["target_rv10_fwd"], fc_map, benchmark_key="iv30")}
            if "iv30" in fc_map
            else {}
        )
        for r in stats_rv:
            r["dm_t_vs_iv30"] = stats_iv.get(r["model"], None)
        summary["forecasts"][sym] = {"source": src, "full_cols": list(full_cols), "rows": stats_rv}

        report_lines.append(f"### {sym} (`{src}`, full features: `{', '.join(full_cols)}`)")
        trows = [
            [
                r["model"], r["n"], f"{r['r2']:.4f}", f"{r['mae']:.4f}", f"{r['rmse']:.4f}",
                f"{r['qlike']:.4f}", f"{r['dm_t_vs_bench']:+.2f}",
                f"{r['dm_t_vs_iv30']:+.2f}" if r["dm_t_vs_iv30"] is not None else "n/a",
            ]
            for r in stats_rv
        ]
        report_lines.append(_md_table(["Model", "N", "R²", "MAE", "RMSE", "QLIKE", "DM t vs RV20", "DM t vs IV30"], trows))
        report_lines.append("")

        # --- B. Feature-group ablation on SPY & QQQ ---
        if sym in ("SPY", "QQQ"):
            groups = {
                "full": list(full_cols),
                "no_persistence (drop rv1/5/22)": [c for c in full_cols if c not in HAR_COLS],
                "no_downside_jump": [c for c in full_cols if c not in ("rv5_down", "rv_jump")],
                "no_vov20": [c for c in full_cols if c != "vov20"],
                "no_iv_term_vvix": [c for c in full_cols if c not in ("iv30", "term_slope", "vvix")],
                "har_only": list(HAR_COLS),
            }
            ab_fcs = {}
            for gname, cols in groups.items():
                if not cols:
                    continue
                ab_fcs[gname] = walk_forward_vol_forecast(feats, feature_cols=cols)
            ab_stats = evaluate_vol_forecasts(feats["target_rv10_fwd"], ab_fcs, benchmark_key="full")
            full_r2 = next(r["r2"] for r in ab_stats if r["model"] == "full")
            full_mae = next(r["mae"] for r in ab_stats if r["model"] == "full")
            for r in ab_stats:
                r["delta_r2"] = round(r["r2"] - full_r2, 4)
                r["delta_mae"] = round(r["mae"] - full_mae, 4)
            summary["ablation"][sym] = ab_stats

    report_lines.append("## B. Feature-Group Ablation (Delta vs `full`)")
    report_lines.append("")
    for sym in ("SPY", "QQQ"):
        report_lines.append(f"### {sym}")
        arows = [
            [r["model"], f"{r['r2']:.4f}", f"{r['delta_r2']:+.4f}", f"{r['mae']:.4f}", f"{r['delta_mae']:+.4f}", f"{r['rmse']:.4f}", f"{r['dm_t_vs_bench']:+.2f}"]
            for r in summary["ablation"][sym]
        ]
        report_lines.append(_md_table(["Variant", "R²", "ΔR²", "MAE", "ΔMAE", "RMSE", "DM t vs Full"], arows))
        report_lines.append("")

    # --- C. Weekly Condor Trading Test (SPY & QQQ) ---
    report_lines.append("## C. Weekly Iron Condor Backtest (Modeled BS, $10k Sleeve, $10 Wide, 50% TP)")
    report_lines.append("")
    for sym in ("SPY", "QQQ"):
        closes, _ = _load_daily_close(sym)
        iv_pct = qqq_iv_pct if sym == "QQQ" else vix_pct
        c_rows = []
        summary["condor"][sym] = []
        for mode in ("always", "rv20", "har", "har_full"):
            for use_term in (False, True):
                res_full = backtest_weekly_condor(
                    closes, iv_pct, symbol=sym, sleeve_usd=10_000.0, width=10.0,
                    vix_3m_ratio=vix_3m_ratio if use_term else None,
                    vol_filter_mode=mode, vix_term_df=vix_term,
                )
                # Separate Dev vs Holdout by year (2025-2026 = HO, <=2024 = Dev)
                dev_pnl = sum(v for k, v in res_full.yearly_pnl_usd.items() if k <= 2024)
                ho_pnl = sum(v for k, v in res_full.yearly_pnl_usd.items() if k >= 2025)
                y2020 = res_full.yearly_pnl_usd.get(2020, 0.0)
                y2022 = res_full.yearly_pnl_usd.get(2022, 0.0)
                label = f"{mode}{'+term' if use_term else ''}"
                row_d = {
                    "variant": label,
                    "total_pnl": res_full.total_pnl_usd,
                    "sharpe": res_full.sharpe,
                    "max_dd": res_full.max_drawdown_usd,
                    "traded": res_full.weeks_traded,
                    "skipped": res_full.weeks_skipped,
                    "win_pct": res_full.win_rate_pct,
                    "dev_pnl": round(dev_pnl, 2),
                    "ho_pnl": round(ho_pnl, 2),
                    "y2020": round(y2020, 2),
                    "y2022": round(y2022, 2),
                }
                summary["condor"][sym].append(row_d)
                c_rows.append([
                    label, f"${row_d['total_pnl']:+,.0f}", f"{row_d['sharpe']:.2f}", f"${row_d['max_dd']:,.0f}",
                    f"{row_d['traded']}/{row_d['skipped']}", f"{row_d['win_pct']:.1f}%",
                    f"${dev_pnl:+,.0f}", f"${ho_pnl:+,.0f}", f"${y2020:+,.0f}", f"${y2022:+,.0f}",
                ])
        report_lines.append(f"### {sym} (`{'VXN' if (sym == 'QQQ' and vxn_series is not None) else 'VIX'}`)")
        report_lines.append(_md_table(["Variant", "Total $", "Sharpe", "MaxDD $", "Tr/Skip", "Win%", "Dev(<=24)", "HO(25-26)", "2020", "2022"], c_rows))
        report_lines.append("")

    # --- D. vix_vrp_timing Equity Strategy Test ---
    report_lines.append("## D. `vix_vrp_timing` Equity Sleeve (Naive `RV21` vs Causal `E[RV10]`, 2 bps/side)")
    report_lines.append("")
    vrows = []
    for sym in ("SPY", "QQQ"):
        bars = _load_daily_ohlcv(sym)
        summary["vrp_equity"][sym] = []
        for mode in ("rv21", "har", "har_full"):
            vr = _run_vrp_variant(bars, vix_term, mode)
            summary["vrp_equity"][sym].append(vr)
            vrows.append([
                f"{sym}/{mode}", f"{vr['dev_ret_pct']:+.1f}% ({vr['dev_bh_pct']:+.1f}%)", f"{vr['dev_sharpe']:.2f}",
                f"{vr['dev_maxdd_pct']:.1f}%", vr["dev_trades"],
                f"{vr['ho_ret_pct']:+.1f}% ({vr['ho_bh_pct']:+.1f}%)", f"{vr['ho_sharpe']:.2f}",
                f"{vr['ho_maxdd_pct']:.1f}%", vr["ho_trades"],
            ])
    report_lines.append(_md_table(["Sym/Mode", "Dev Ret (B&H)", "Dev SR", "Dev DD", "Dev Tr", "HO Ret (B&H)", "HO SR", "HO DD", "HO Tr"], vrows))
    report_lines.append("")

    # Auto-verdict summary
    spy_fc = {r["model"]: r for r in summary["forecasts"]["SPY"]["rows"]}
    qqq_fc = {r["model"]: r for r in summary["forecasts"]["QQQ"]["rows"]}
    report_lines.extend([
        "## Verdict",
        "",
        f"- **Forecast edge:** SPY `har_full` R²={spy_fc['har_full']['r2']:.4f} (DM t vs RV20 `{spy_fc['har_full']['dm_t_vs_bench']:+.2f}`, vs IV30 `{spy_fc['har_full']['dm_t_vs_iv30']:+.2f}`); "
        f"QQQ `har_full` R²={qqq_fc['har_full']['r2']:.4f} (DM t vs RV20 `{qqq_fc['har_full']['dm_t_vs_bench']:+.2f}`, vs IV30 `{qqq_fc['har_full']['dm_t_vs_iv30']:+.2f}`).",
        "- Keep default `rv20` in live shadow runner until actual live Alpaca option-quote ledger verifies real fill edge vs BS model credit; use `--vol-filter har|har_full` in `trader condor backtest` for side-by-side comparison.",
        "- Note: Condor backtest uses Black-Scholes modeled pricing with fixed skew (not historical OPRA quotes); confirm realized spreads via `trader condor plan --log-shadow`.",
        "",
    ])

    (OUT_DIR / "report.md").write_text("\n".join(report_lines))
    (OUT_DIR / "results.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote {OUT_DIR / 'report.md'}")
    print("\n".join(report_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
