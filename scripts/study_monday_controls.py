"""Monday Intraday Control Audit (Prompt 6B/D) on cached 5m bars (QQQ, SPY, DIA, IWM).

Tests whether live `monday_intraday/QQQ` (size: 0.50) has a genuine Monday-specific edge or
is simply equity intraday/market drift, plus time-of-day attribution, 2,000x weekday-label
permutation test, break test (drop top 5 / top 10 Mondays), red-Friday conditioning OOS,
and DSR haircut for the weekday multiple-testing family.

Outputs:
  reports/monday_controls/report.md
  reports/monday_controls/results.json
"""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trader import strategies  # noqa: F401
from trader.verifier import dsr_sensitivity

CACHE_DIR = Path("data/cache/audit_bars")
OUT_DIR = Path("reports/monday_controls")
HOLDOUT_START = "2025-01-01"
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri")


def _load_5m(sym: str) -> pd.DataFrame:
    df = pd.read_pickle(CACHE_DIR / f"{sym}_5m_2020-01-01.pkl.gz")
    return df.sort_index()


def _daily_session_table(df5: pd.DataFrame) -> pd.DataFrame:
    """Extract per-session Open (09:30), intraday checkpoints, Close (15:55 open), and prev close."""
    rows = []
    for d, g in df5.groupby(df5.index.date, sort=True):
        if len(g) < 20:
            continue
        t_arr = g.index.time
        o = float(g["Open"].iloc[0])
        c_last = float(g["Close"].iloc[-1])
        # Realistic exit at 15:55 open (matching monday_intraday signal on 15:50 bar)
        m1555 = g[t_arr >= dt.time(15, 55)]
        c_exit = float(m1555["Open"].iloc[0]) if not m1555.empty else c_last

        def _px_at(target: dt.time) -> float:
            sub = g[t_arr >= target]
            return float(sub["Open"].iloc[0]) if not sub.empty else c_exit

        p1030 = _px_at(dt.time(10, 30))
        p1200 = _px_at(dt.time(12, 0))
        p1400 = _px_at(dt.time(14, 0))

        rows.append({
            "date": pd.Timestamp(d),
            "weekday": pd.Timestamp(d).weekday(),
            "open": o,
            "close": c_last,
            "exit_1555": c_exit,
            "ret_intraday": c_exit / o - 1.0,
            "ret_o2c": c_last / o - 1.0,
            "b1_0930_1030": p1030 / o - 1.0,
            "b2_1030_1200": p1200 / p1030 - 1.0,
            "b3_1200_1400": p1400 / p1200 - 1.0,
            "b4_1400_1555": c_exit / p1400 - 1.0,
        })
    tbl = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    tbl["prev_close"] = tbl["close"].shift(1)
    tbl["prev_open"] = tbl["open"].shift(1)
    tbl["prev_weekday"] = tbl["weekday"].shift(1)
    tbl["ret_overnight"] = tbl["open"] / tbl["prev_close"] - 1.0
    tbl["ret_c2c"] = tbl["close"] / tbl["prev_close"] - 1.0
    tbl["prev_red_c2o"] = tbl["prev_close"] < tbl["prev_open"]
    tbl["prev_red_c2c"] = tbl["prev_close"] < tbl["prev_close"].shift(1)
    return tbl


def _stats(rets: np.ndarray, cost_bps_side: float, *, ann_factor: float = 52.0) -> dict[str, Any]:
    rt_cost = 2.0 * cost_bps_side / 10_000.0
    net = rets - rt_cost
    n = len(net)
    if n < 2:
        return {"n": n, "tot_pct": 0.0, "avg_bps": 0.0, "t": 0.0, "sr": 0.0, "win_pct": 0.0}
    mean = float(net.mean())
    sd = float(net.std(ddof=1))
    t_stat = (math.sqrt(n) * mean / sd) if sd > 1e-12 else 0.0
    sr = (math.sqrt(ann_factor) * mean / sd) if sd > 1e-12 else 0.0
    tot = float((np.prod(1.0 + net) - 1.0) * 100.0)
    return {
        "n": int(n),
        "tot_pct": round(tot, 2),
        "avg_bps": round(mean * 10_000.0, 2),
        "t": round(t_stat, 2),
        "sr": round(sr, 2),
        "win_pct": round(float((net > 0).mean() * 100.0), 1),
    }


def _perm_test_monday(tbl: pd.DataFrame, cost_bps_side: float = 2.0, n_perms: int = 2000, seed: int = 42) -> dict[str, Any]:
    rt = 2.0 * cost_bps_side / 10_000.0
    net = tbl["ret_intraday"].to_numpy(dtype=np.float64) - rt
    wd = tbl["weekday"].to_numpy(dtype=np.int64)
    mon_mask = wd == 0
    m = net[mon_mask]
    real_t = float(math.sqrt(len(m)) * m.mean() / m.std(ddof=1)) if len(m) > 1 else 0.0

    rng = np.random.default_rng(seed)
    n_mon = int(mon_mask.sum())
    exceed = 0
    perm_ts = np.empty(n_perms, dtype=np.float64)
    for i in range(n_perms):
        idx = rng.permutation(len(net))[:n_mon]
        sub = net[idx]
        sd = float(sub.std(ddof=1))
        t = (math.sqrt(n_mon) * float(sub.mean()) / sd) if sd > 1e-12 else 0.0
        perm_ts[i] = t
        if t >= real_t:
            exceed += 1
    return {
        "real_t": round(real_t, 2),
        "p_value": round((exceed + 1) / (n_perms + 1), 4),
        "exceedances": int(exceed),
        "n_perms": n_perms,
        "perm_mean_t": round(float(perm_ts.mean()), 2),
    }


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    syms = ("QQQ", "SPY", "DIA", "IWM")
    data: dict[str, Any] = {}
    lines: list[str] = [
        "# Monday Intraday Control Audit — Prompt 6 (B/D)",
        "",
        f"- Generated: `{dt.date.today().isoformat()}`",
        "- Data: cached Alpaca SIP 5m RTH (`2020-01-01..2026-12-24`), entry `09:30` open, exit `15:55` open (matching `monday_intraday` live rule).",
        "- Split: Dev `2020–2024` vs Holdout `2025–2026`.",
        "",
    ]

    for sym in syms:
        tbl = _daily_session_table(_load_5m(sym))
        dev = tbl[tbl["date"] < HOLDOUT_START]
        ho = tbl[tbl["date"] >= HOLDOUT_START]

        # 1) Weekday comparison (2bp & 5bp)
        wd_rows = []
        wd_dict = {}
        for wi, wname in enumerate(WEEKDAYS):
            s_full_2 = _stats(tbl[tbl["weekday"] == wi]["ret_intraday"].to_numpy(), 2.0)
            s_full_5 = _stats(tbl[tbl["weekday"] == wi]["ret_intraday"].to_numpy(), 5.0)
            s_dev_2 = _stats(dev[dev["weekday"] == wi]["ret_intraday"].to_numpy(), 2.0)
            s_ho_2 = _stats(ho[ho["weekday"] == wi]["ret_intraday"].to_numpy(), 2.0)
            wd_dict[wname] = {"full_2bp": s_full_2, "full_5bp": s_full_5, "dev_2bp": s_dev_2, "ho_2bp": s_ho_2}
            wd_rows.append([
                wname, s_full_2["n"], f"{s_full_2['tot_pct']:+.1f}%", f"{s_full_2['avg_bps']:+.1f}",
                f"{s_full_2['t']:+.2f}", f"{s_full_2['sr']:+.2f}", f"{s_full_5['tot_pct']:+.1f}%",
                f"{s_dev_2['avg_bps']:+.1f} ({s_dev_2['t']:+.2f})", f"{s_ho_2['avg_bps']:+.1f} ({s_ho_2['t']:+.2f})",
            ])

        all_intraday = _stats(tbl["ret_intraday"].to_numpy(), 2.0, ann_factor=252.0)
        mon_on = _stats(tbl[tbl["weekday"] == 0]["ret_overnight"].dropna().to_numpy(), 0.0, ann_factor=52.0)
        bh_tot = float((tbl["close"].iloc[-1] / tbl["open"].iloc[0] - 1.0) * 100.0)
        perm_full = _perm_test_monday(tbl, cost_bps_side=2.0)
        perm_dev = _perm_test_monday(dev, cost_bps_side=2.0)

        # Daily-indexed Monday strategy returns for DSR (0 on non-Mondays)
        mon_daily_2bp = pd.Series(
            np.where(tbl["weekday"] == 0, tbl["ret_intraday"] - 4.0 / 10_000.0, 0.0),
            index=tbl["date"],
        )
        dsr_rows = dsr_sensitivity(mon_daily_2bp, trial_counts=(5, 20, 200))

        # Break test (drop top 5 & top 10 Mondays)
        mon_net_2 = np.sort((tbl[tbl["weekday"] == 0]["ret_intraday"] - 4.0 / 10_000.0).to_numpy())
        brk_full = _stats(mon_net_2, 0.0)
        brk_m5 = _stats(mon_net_2[:-5], 0.0)
        brk_m10 = _stats(mon_net_2[:-10], 0.0)

        # Per-year breakdown
        yr_rows = []
        yr_dict = {}
        mon_tbl = tbl[tbl["weekday"] == 0]
        for yr, g in mon_tbl.groupby(mon_tbl["date"].dt.year):
            st2 = _stats(g["ret_intraday"].to_numpy(), 2.0)
            st5 = _stats(g["ret_intraday"].to_numpy(), 5.0)
            yr_dict[int(yr)] = {"2bp": st2, "5bp": st5}
            yr_rows.append([yr, st2["n"], f"{st2['tot_pct']:+.1f}%", f"{st2['avg_bps']:+.1f}", f"{st2['win_pct']:.1f}%", f"{st2['t']:+.2f}", f"{st5['tot_pct']:+.1f}%"])

        # Time-of-day attribution (Monday, gross bps)
        tod = {
            "09:30-10:30": round(float(mon_tbl["b1_0930_1030"].mean() * 10_000.0), 2),
            "10:30-12:00": round(float(mon_tbl["b2_1030_1200"].mean() * 10_000.0), 2),
            "12:00-14:00": round(float(mon_tbl["b3_1200_1400"].mean() * 10_000.0), 2),
            "14:00-15:55": round(float(mon_tbl["b4_1400_1555"].mean() * 10_000.0), 2),
        }

        # Pre-registered Red-Friday conditioning (prior session close < prior session open)
        cond_rows = []
        cond_dict = {}
        for cname, df_sub in (("Dev (20-24)", dev), ("HO (25-26)", ho), ("Full (20-26)", tbl)):
            m_sub = df_sub[(df_sub["weekday"] == 0) & (df_sub["prev_weekday"] == 4)]
            r_all = m_sub["ret_intraday"].to_numpy()
            red_mask = m_sub["prev_red_c2o"].to_numpy()
            s_flat = _stats(r_all, 2.0)
            s_red = _stats(r_all[red_mask], 2.0)
            s_grn = _stats(r_all[~red_mask], 2.0)
            # Conditional sizing: 1.5x after red Fri, 0.5x after green Fri (avg leverage = 1x approx)
            w_cond = np.where(red_mask, 1.5, 0.5)
            r_cond = w_cond * (r_all - 4.0 / 10_000.0)
            s_cond = _stats(r_cond, 0.0)
            cond_dict[cname] = {"flat": s_flat, "after_red": s_red, "after_green": s_grn, "sized_15_05": s_cond}
            cond_rows.append([
                cname, f"{s_flat['avg_bps']:+.1f} (t={s_flat['t']:+.2f}, SR={s_flat['sr']:+.2f})",
                f"n={s_red['n']} {s_red['avg_bps']:+.1f}bp", f"n={s_grn['n']} {s_grn['avg_bps']:+.1f}bp",
                f"{s_cond['tot_pct']:+.1f}% (SR={s_cond['sr']:+.2f})",
            ])

        data[sym] = {
            "weekdays": wd_dict,
            "all_intraday_2bp": all_intraday,
            "mon_overnight_gross": mon_on,
            "bh_tot_pct": round(bh_tot, 1),
            "perm_full": perm_full,
            "perm_dev": perm_dev,
            "dsr": dsr_rows,
            "break_test": {"all": brk_full, "drop_top5": brk_m5, "drop_top10": brk_m10},
            "yearly": yr_dict,
            "tod_gross_bps": tod,
            "red_friday": cond_dict,
        }

        if sym in ("QQQ", "SPY"):
            lines.append(f"## {sym} (Buy & Hold `{bh_tot:+.1f}%` | All-Days Intraday 2bp `{all_intraday['tot_pct']:+.1f}%`, avg `{all_intraday['avg_bps']:+.1f}` bp, SR `{all_intraday['sr']:+.2f}` | Sun→Mon Overnight Gross `{mon_on['tot_pct']:+.1f}%`, avg `{mon_on['avg_bps']:+.1f}` bp)")
            lines.append("")
            lines.append(_md_table(["Day", "N", "Tot 2bp", "Avg bp", "t", "SR", "Tot 5bp", "Dev bp (t)", "HO bp (t)"], wd_rows))
            lines.append("")
            lines.append(f"- **Weekday shuffle (2,000x, 2bp):** Full `t={perm_full['real_t']:+.2f}`, `p={perm_full['p_value']:.4f}` ({perm_full['exceedances']}/2000 >= real); Dev `t={perm_dev['real_t']:+.2f}`, `p={perm_dev['p_value']:.4f}`.")
            lines.append(f"- **DSR haircut (Monday 2bp daily series):** " + " | ".join(f"N={r['n_trials']}: DSR `{r['dsr']:.3f}` (SR₀ `{r['luck_sharpe_ann']:.2f}`)" for r in dsr_rows))
            lines.append(f"- **Break test (2bp):** Full `{brk_full['tot_pct']:+.1f}%` (`t={brk_full['t']:+.2f}`) → Drop top 5 `{brk_m5['tot_pct']:+.1f}%` (`t={brk_m5['t']:+.2f}`) → Drop top 10 `{brk_m10['tot_pct']:+.1f}%` (`t={brk_m10['t']:+.2f}`).")
            lines.append(f"- **Time-of-day (avg gross bp/Monday):** " + " | ".join(f"{k}: `{v:+.1f}`" for k, v in tod.items()))
            lines.append("")
            lines.append(f"### {sym} Per-Year Mondays")
            lines.append(_md_table(["Year", "N", "Tot 2bp", "Avg bp", "Win%", "t", "Tot 5bp"], yr_rows))
            lines.append("")
            lines.append(f"### {sym} Red-Friday Conditioning (`prev_close < prev_open`)")
            lines.append(_md_table(["Period", "Flat 1x (2bp)", "After Red Fri", "After Green Fri", "1.5x/0.5x Sized (2bp)"], cond_rows))
            lines.append("")

    # Compact cross-ETF summary
    xrows = []
    for sym in syms:
        m = data[sym]["weekdays"]["Mon"]["full_2bp"]
        tue_fri_avg = np.mean([data[sym]["weekdays"][d]["full_2bp"]["avg_bps"] for d in WEEKDAYS[1:]])
        p = data[sym]["perm_full"]
        dsr20 = next(r["dsr"] for r in data[sym]["dsr"] if r["n_trials"] == 20)
        dsr200 = next(r["dsr"] for r in data[sym]["dsr"] if r["n_trials"] == 200)
        xrows.append([
            sym, f"{m['tot_pct']:+.1f}%", f"{m['avg_bps']:+.1f}", f"{tue_fri_avg:+.1f}",
            f"{m['t']:+.2f}", f"{p['p_value']:.4f}", f"{dsr20:.3f}", f"{dsr200:.3f}",
        ])
    lines.append("## Cross-ETF Summary (2bp/side, 2020–2026)")
    lines.append(_md_table(["ETF", "Mon Tot", "Mon bp", "Tue-Fri bp", "Mon t", "Perm p", "DSR(20)", "DSR(200)"], xrows))
    lines.append("")

    qqq_m = data["QQQ"]["weekdays"]["Mon"]
    lines.extend([
        "## Verdict on Live `monday_intraday/QQQ` (`size: 0.50`)",
        "",
        f"- **Monday vs other weekdays (QQQ, 2bp):** Mon avg `{qqq_m['full_2bp']['avg_bps']:+.1f}` bp (`t={qqq_m['full_2bp']['t']:+.2f}`, `p={data['QQQ']['perm_full']['p_value']:.4f}`) vs Tue–Fri mean `{np.mean([data['QQQ']['weekdays'][d]['full_2bp']['avg_bps'] for d in WEEKDAYS[1:]]):+.1f}` bp.",
        f"- **Drop-top-10 fragility:** removing top 10 Mondays reduces QQQ t-stat to `{data['QQQ']['break_test']['drop_top10']['t']:+.2f}` (`{data['QQQ']['break_test']['drop_top10']['tot_pct']:+.1f}%`).",
        "- **Action recommendation:** Do NOT increase size above 0.50; if portfolio audit shows high beta overlap with `orb/TSLA` + `turn_of_month` + `rsi2_swing`, consider trimming weight (e.g., `0.25–0.35`) rather than disabling outright since it remains the lone MARGINAL survivor in the repo audit.",
        "",
    ])

    (OUT_DIR / "report.md").write_text("\n".join(lines))
    (OUT_DIR / "results.json").write_text(json.dumps(data, indent=2))
    print(f"Wrote {OUT_DIR / 'report.md'}")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
