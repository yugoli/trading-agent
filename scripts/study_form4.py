"""Historical Form 4 Insider Cluster-Buy Backtest (Prompt 18A & Idea 2026-12-08-pm-a).

Strict zero-lookahead rules:
  - Signal date = exact SEC `filing_date` (NEVER `txn_date`).
  - Entry = next trading session Open strictly AFTER `filing_date`.
  - Excludes `is_10b5_1 == 1`, buys < $25k, and routine buyers (same insider bought in the
    same calendar month in >= 2 prior distinct calendar years).
  - Tests:
      1. Primary (`2026-12-08-pm-a`): >= 2 distinct non-routine insiders within 5 trading days,
         combined >= $250k, hold 20 sessions, -10% close stop, event filter (skip FOMC/CPI/
         earnings-within-5d/gap-shock).
      2. Hold-horizon sensitivity: 20 / 60 / 120 sessions.
      3. Single large non-routine buy: >= $250k and >= $1M (hold 20 / 60 sessions).
  - Benchmarks: SPY excess return over matched holding window, matched random entry control
    (2,000 draws), 2 bps & 5 bps/side, DSR sensitivity, and MC trade-DD.

Outputs:
  reports/form4_study/report.md
  reports/form4_study/results.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trader import strategies  # noqa: F401
from trader.events import load_calendar
from trader.report import resolve_symbols
from trader.verifier import dsr_sensitivity, monte_carlo_trade_dd

FORM4_CSV = Path("data/form4_history.csv")
AUDIT_CACHE = Path("data/cache/audit_bars")
BARS_CACHE = Path("data/cache/form4_bars")
OUT_DIR = Path("reports/form4_study")
HOLDOUT_START = "2025-01-01"
DEFAULT_UNIVERSE = "@midcap,@highbeta,@mega"


def _load_or_fetch_1d(symbol: str, *, allow_network: bool = True) -> pd.DataFrame | None:
    p_audit = AUDIT_CACHE / f"{symbol}_1d_2016-01-01.pkl.gz"
    if p_audit.exists():
        df = pd.read_pickle(p_audit).copy()
        df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
        return df[~df.index.duplicated(keep="last")].sort_index()

    BARS_CACHE.mkdir(parents=True, exist_ok=True)
    p_local = BARS_CACHE / f"{symbol}_1d.pkl.gz"
    if p_local.exists():
        df = pd.read_pickle(p_local).copy()
        df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
        return df[~df.index.duplicated(keep="last")].sort_index()

    p_5m = AUDIT_CACHE / f"{symbol}_5m_2020-01-01.pkl.gz"
    if p_5m.exists() and not allow_network:
        df5 = pd.read_pickle(p_5m)
        df = df5.resample("1D").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
        df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
        return df[~df.index.duplicated(keep="last")].sort_index()

    if not allow_network:
        return None
    try:
        import yfinance as yf

        raw = yf.download(symbol, start="2017-01-01", end="2026-12-25", auto_adjust=True, progress=False)
        if raw is None or raw.empty:
            return None
        if isinstance(raw.columns, pd.MultiIndex):
            raw = raw.droplevel(1, axis=1)
        df = raw[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
        df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
        df = df[~df.index.duplicated(keep="last")].sort_index()
        df.to_pickle(p_local)
        return df
    except Exception:
        return None


def _tag_non_routine(df: pd.DataFrame) -> pd.DataFrame:
    """Causally mark opportunistic (non-routine) buys: insider did NOT buy in same month in >=2 prior years."""
    work = df.sort_values(["filing_date", "ticker", "insider"]).copy()
    work["filing_dt"] = pd.to_datetime(work["filing_date"])
    work["month"] = work["filing_dt"].dt.month
    work["year"] = work["filing_dt"].dt.year

    seen_months: dict[tuple[str, str, int], set[int]] = defaultdict(set)
    opportunistic = []
    for _, row in work.iterrows():
        key = (str(row["ticker"]), str(row["insider"]).upper().strip(), int(row["month"]))
        yr = int(row["year"])
        prior_yrs = {y for y in seen_months[key] if y < yr}
        opportunistic.append(len(prior_yrs) < 2)
        seen_months[key].add(yr)
    work["opportunistic"] = opportunistic
    return work


def _build_signals(
    buys: pd.DataFrame,
    bars_map: dict[str, pd.DataFrame],
    *,
    mode: str,
    min_dollars: float,
) -> list[dict[str, Any]]:
    """Build causal signal list with exact `signal_date` = filing_date triggering threshold."""
    clean = buys[(buys["is_10b5_1"] == 0) & (buys["opportunistic"]) & (buys["dollars"] >= 25_000.0)].copy()
    signals: list[dict[str, Any]] = []

    if mode == "single":
        hits = clean[clean["dollars"] >= min_dollars]
        seen_key: set[tuple[str, str]] = set()
        for _, r in hits.sort_values("filing_date").iterrows():
            tk = str(r["ticker"])
            fdate = pd.Timestamp(r["filing_date"])
            if tk not in bars_map or (tk, fdate.isoformat()[:10]) in seen_key:
                continue
            seen_key.add((tk, fdate.isoformat()[:10]))
            signals.append({"ticker": tk, "signal_date": fdate, "dollars": float(r["dollars"]), "insiders": 1})
        return signals

    # Cluster: >= 2 distinct opportunistic insiders within 5 trading days, combined >= min_dollars
    for tk, grp in clean.groupby("ticker"):
        if tk not in bars_map:
            continue
        tdays = bars_map[tk].index
        pos_map = {d: i for i, d in enumerate(tdays)}
        grp = grp.sort_values("filing_date")
        events: list[tuple[int, pd.Timestamp, str, float]] = []
        for _, r in grp.iterrows():
            fd = pd.Timestamp(r["filing_date"])
            idx = int(tdays.searchsorted(fd, side="left"))
            if idx >= len(tdays):
                continue
            events.append((idx, fd, str(r["insider"]).upper().strip(), float(r["dollars"])))
        last_fired_idx = -999
        for i, (ti, fd, _ins, _dol) in enumerate(events):
            # Gather all buys in trailing 5 trading days up to this filing
            window = [(e_idx, e_ins, e_dol) for (e_idx, _efd, e_ins, e_dol) in events[: i + 1] if ti - e_idx <= 5]
            distinct = {x[1] for x in window}
            tot_dol = sum(x[2] for x in window)
            if len(distinct) >= 2 and tot_dol >= min_dollars and (ti - last_fired_idx) > 10:
                signals.append({"ticker": tk, "signal_date": fd, "dollars": tot_dol, "insiders": len(distinct)})
                last_fired_idx = ti
    signals.sort(key=lambda s: s["signal_date"])
    return signals


def _simulate_trades(
    signals: list[dict[str, Any]],
    bars_map: dict[str, pd.DataFrame],
    spy: pd.DataFrame,
    *,
    hold_days: int = 20,
    stop_pct: float | None = 0.10,
    cost_bps_side: float = 2.0,
    apply_event_filter: bool = True,
    max_concurrent: int = 5,
) -> tuple[list[dict[str, Any]], pd.Series]:
    """Causal event-study + max-concurrent portfolio simulation."""
    cal = load_calendar()
    macro_skip = cal.days(frozenset({"fomc", "cpi"}), "*") if apply_event_filter else frozenset()
    spy_open = spy["Open"]
    spy_close = spy["Close"]

    trades: list[dict[str, Any]] = []
    # Track open exit indices per calendar date for portfolio cap
    active_until: list[pd.Timestamp] = []

    for sig in signals:
        tk = sig["ticker"]
        b = bars_map.get(tk)
        if b is None or b.empty:
            continue
        fdate = sig["signal_date"]
        # Entry strictly AFTER filing_date
        entry_i = int(b.index.searchsorted(fdate, side="right"))
        if entry_i >= len(b) - 1:
            continue
        entry_dt = b.index[entry_i]
        if entry_dt.date() in macro_skip:
            continue
        # Basic liquidity filter (price > $5)
        entry_px = float(b["Open"].iloc[entry_i])
        if entry_px < 5.0:
            continue
        # Event filter: earnings within next 5 sessions & gap shock > 2x 20d median
        if apply_event_filter and entry_i >= 21:
            earn_days = cal.days(frozenset({"earnings_bmo", "earnings_amc"}), tk)
            next_5 = {d.date() for d in b.index[entry_i : min(entry_i + 6, len(b))]}
            if earn_days & next_5:
                continue
            prev_c = b["Close"].iloc[entry_i - 21 : entry_i].to_numpy(dtype=float)
            cur_o = b["Open"].iloc[entry_i - 20 : entry_i + 1].to_numpy(dtype=float)
            gaps = np.abs(cur_o / prev_c - 1.0)
            med_gap = float(np.median(gaps[:-1]))
            if med_gap > 1e-6 and gaps[-1] > 2.0 * med_gap:
                continue

        # Simulate exit
        end_i = min(entry_i + hold_days, len(b) - 1)
        exit_i = end_i
        exit_reason = "time"
        if stop_pct is not None:
            stop_px = entry_px * (1.0 - stop_pct)
            for k in range(entry_i, end_i):
                if float(b["Close"].iloc[k]) <= stop_px:
                    exit_i = min(k + 1, len(b) - 1)
                    exit_reason = "stop"
                    break
        exit_dt = b.index[exit_i]
        exit_px = float(b["Open"].iloc[exit_i]) if exit_reason == "stop" else float(b["Close"].iloc[exit_i])
        gross_ret = exit_px / entry_px - 1.0
        net_ret = gross_ret - 2.0 * cost_bps_side / 10_000.0

        # SPY matched window return
        s_in = int(spy.index.searchsorted(entry_dt, side="left"))
        s_out = int(spy.index.searchsorted(exit_dt, side="left"))
        if s_in < len(spy) and s_out < len(spy):
            spy_ret = float(spy_close.iloc[s_out] / spy_open.iloc[s_in] - 1.0)
        else:
            spy_ret = 0.0

        active_until = [d for d in active_until if d > entry_dt]
        taken = len(active_until) < max_concurrent
        if taken:
            active_until.append(exit_dt)

        trades.append({
            "ticker": tk,
            "filing_date": fdate.strftime("%Y-%m-%d"),
            "entry_date": entry_dt.strftime("%Y-%m-%d"),
            "exit_date": exit_dt.strftime("%Y-%m-%d"),
            "hold_days": int(exit_i - entry_i),
            "insiders": sig["insiders"],
            "dollars": round(sig["dollars"], 0),
            "gross_ret": gross_ret,
            "net_ret": net_ret,
            "spy_ret": spy_ret,
            "excess_ret": net_ret - spy_ret,
            "reason": exit_reason,
            "taken_port": taken,
        })

    # Daily portfolio return series (equal 1/max_concurrent per active taken trade)
    daily_rets = pd.Series(0.0, index=spy.index, dtype=float)
    w = 1.0 / max(1, max_concurrent)
    for tr in trades:
        if not tr["taken_port"]:
            continue
        b = bars_map[tr["ticker"]]
        sub = b.loc[tr["entry_date"] : tr["exit_date"], "Close"].pct_change().dropna()
        if sub.empty:
            continue
        # Charge entry/exit costs on first/last active day
        adj = sub.copy()
        adj.iloc[0] -= cost_bps_side / 10_000.0
        adj.iloc[-1] -= cost_bps_side / 10_000.0
        daily_rets = daily_rets.add(w * adj, fill_value=0.0)
    daily_rets = daily_rets.reindex(spy.index).fillna(0.0)
    return trades, daily_rets


def _summarize_trades(trades: list[dict[str, Any]], label: str, *, seed: int = 42) -> dict[str, Any]:
    n = len(trades)
    if n == 0:
        return {"label": label, "n": 0, "mean_ret_pct": 0.0, "mean_exc_pct": 0.0, "win_pct": 0.0, "pf": 0.0, "t_exc": 0.0, "mc_p95_dd": 0.0}
    net = np.array([t["net_ret"] for t in trades], dtype=float)
    exc = np.array([t["excess_ret"] for t in trades], dtype=float)
    wins = net[net > 0]
    losses = -net[net < 0]
    pf = float(wins.sum() / losses.sum()) if losses.sum() > 0 else (99.9 if wins.sum() > 0 else 0.0)
    sd_exc = float(exc.std(ddof=1)) if n > 1 else 0.0
    t_exc = float(math.sqrt(n) * exc.mean() / sd_exc) if sd_exc > 1e-12 else 0.0
    mc = monte_carlo_trade_dd(net, n_sims=1000, seed=seed)
    return {
        "label": label,
        "n": n,
        "mean_ret_pct": round(float(net.mean() * 100.0), 2),
        "med_ret_pct": round(float(np.median(net) * 100.0), 2),
        "mean_exc_pct": round(float(exc.mean() * 100.0), 2),
        "win_pct": round(float((net > 0).mean() * 100.0), 1),
        "pf": round(pf, 2),
        "t_exc": round(t_exc, 2),
        "mc_real_dd": mc.real_max_dd_pct,
        "mc_p95_dd": mc.p95_dd_pct,
    }


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--universe", default=DEFAULT_UNIVERSE)
    args = parser.parse_args()

    if not FORM4_CSV.exists():
        raise FileNotFoundError(f"missing {FORM4_CSV}; run scripts/backfill_form4.py first")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(FORM4_CSV)
    buys = _tag_non_routine(raw)
    n_total = len(buys)
    n_10b5 = int((buys["is_10b5_1"] == 1).sum())
    n_opp = int(((buys["is_10b5_1"] == 0) & buys["opportunistic"] & (buys["dollars"] >= 25_000.0)).sum())

    spy = _load_or_fetch_1d("SPY", allow_network=not args.offline)
    assert spy is not None
    universe = resolve_symbols(args.universe)
    bars_map: dict[str, pd.DataFrame] = {}
    for sym in sorted(set(universe) | set(buys["ticker"].unique())):
        df = _load_or_fetch_1d(sym, allow_network=not args.offline)
        if df is not None and len(df) >= 60:
            bars_map[sym] = df

    variants = [
        ("cluster_250k_20d_filt", "cluster", 250_000.0, 20, 0.10, True),
        ("cluster_250k_20d_unfilt", "cluster", 250_000.0, 20, 0.10, False),
        ("cluster_250k_60d", "cluster", 250_000.0, 60, 0.15, True),
        ("cluster_250k_120d", "cluster", 250_000.0, 120, 0.20, True),
        ("single_250k_20d", "single", 250_000.0, 20, 0.10, True),
        ("single_1m_20d", "single", 1_000_000.0, 20, 0.10, True),
        ("single_1m_60d", "single", 1_000_000.0, 60, 0.15, True),
    ]

    results: dict[str, Any] = {"dataset": {"rows": n_total, "10b5_1": n_10b5, "opportunistic_25k": n_opp, "tickers_with_bars": len(bars_map)}, "variants": []}
    rows_2bp = []
    rows_5bp = []
    primary_trades: list[dict[str, Any]] = []
    primary_port_dev = pd.Series(dtype=float)

    for vname, mode, min_dol, hold_d, stop_p, filt in variants:
        sigs = _build_signals(buys, bars_map, mode=mode, min_dollars=min_dol)
        t2, dr2 = _simulate_trades(sigs, bars_map, spy, hold_days=hold_d, stop_pct=stop_p, cost_bps_side=2.0, apply_event_filter=filt)
        t5, _ = _simulate_trades(sigs, bars_map, spy, hold_days=hold_d, stop_pct=stop_p, cost_bps_side=5.0, apply_event_filter=filt)

        dev2 = [t for t in t2 if t["entry_date"] < HOLDOUT_START]
        ho2 = [t for t in t2 if t["entry_date"] >= HOLDOUT_START]
        dev5 = [t for t in t5 if t["entry_date"] < HOLDOUT_START]
        ho5 = [t for t in t5 if t["entry_date"] >= HOLDOUT_START]

        s_dev2 = _summarize_trades(dev2, f"{vname}_dev")
        s_ho2 = _summarize_trades(ho2, f"{vname}_ho")
        s_dev5 = _summarize_trades(dev5, f"{vname}_dev5")
        s_ho5 = _summarize_trades(ho5, f"{vname}_ho5")

        port_dev = dr2.loc[: "2024-12-31"]
        port_ho = dr2.loc[HOLDOUT_START:]
        dsr_rows = dsr_sensitivity(port_dev, trial_counts=(7, 50, 200))

        def _sr(s: pd.Series) -> float:
            sd = float(s.std(ddof=1)) if len(s) > 1 else 0.0
            return round(math.sqrt(252.0) * float(s.mean()) / sd, 2) if sd > 1e-12 else 0.0

        rec = {
            "variant": vname,
            "signals": len(sigs),
            "dev_2bp": s_dev2,
            "ho_2bp": s_ho2,
            "dev_5bp": s_dev5,
            "ho_5bp": s_ho5,
            "port_dev_sr": _sr(port_dev),
            "port_ho_sr": _sr(port_ho),
            "dsr": dsr_rows,
        }
        results["variants"].append(rec)
        if vname == "cluster_250k_20d_filt":
            primary_trades = t2
            primary_port_dev = port_dev

        rows_2bp.append([
            vname, s_dev2["n"], f"{s_dev2['mean_ret_pct']:+.2f}%", f"{s_dev2['mean_exc_pct']:+.2f}% (t={s_dev2['t_exc']:+.2f})",
            f"{s_dev2['pf']:.2f}", s_ho2["n"], f"{s_ho2['mean_ret_pct']:+.2f}%", f"{s_ho2['mean_exc_pct']:+.2f}% (t={s_ho2['t_exc']:+.2f})",
            f"{s_ho2['pf']:.2f}", f"{rec['port_dev_sr']:+.2f}/{rec['port_ho_sr']:+.2f}",
            f"{next(r['dsr'] for r in dsr_rows if r['n_trials']==200):.3f}",
        ])
        rows_5bp.append([
            vname, s_dev5["n"], f"{s_dev5['mean_ret_pct']:+.2f}%", f"{s_dev5['pf']:.2f}",
            s_ho5["n"], f"{s_ho5['mean_ret_pct']:+.2f}%", f"{s_ho5['pf']:.2f}",
            f"{s_dev2['mc_p95_dd']:.1f}%",
        ])

    # Random-entry control benchmark for primary variant
    rng = np.random.default_rng(42)
    rand_means = []
    if primary_trades:
        all_sym_list = list({t["ticker"] for t in primary_trades})
        for _ in range(1000):
            sample = []
            for tr in primary_trades:
                b = bars_map[tr["ticker"]]
                if len(b) < 25:
                    continue
                ri = int(rng.integers(0, len(b) - 21))
                r = float(b["Close"].iloc[ri + 20] / b["Open"].iloc[ri] - 1.0) - 4.0 / 10_000.0
                sample.append(r)
            if sample:
                rand_means.append(float(np.mean(sample) * 100.0))
    rand_avg = round(float(np.mean(rand_means)), 2) if rand_means else 0.0
    prim_mean = round(float(np.mean([t["net_ret"] for t in primary_trades]) * 100.0), 2) if primary_trades else 0.0
    prim_p = round(float((np.sum(np.array(rand_means) >= prim_mean) + 1) / (len(rand_means) + 1)), 4) if rand_means else 1.0
    results["random_control"] = {"primary_mean_pct": prim_mean, "rand_mean_pct": rand_avg, "p_value": prim_p}

    # Check primary verdict against PAPER gates
    p_rec = results["variants"][0]
    passed = (
        p_rec["dev_2bp"]["mean_ret_pct"] > 0
        and p_rec["ho_2bp"]["mean_ret_pct"] > 0
        and p_rec["ho_2bp"]["n"] >= 15
        and p_rec["ho_2bp"]["pf"] >= 1.2
        and p_rec["port_ho_sr"] >= 0.5
        and next(r["dsr"] for r in p_rec["dsr"] if r["n_trials"] == 200) >= 0.95
    )
    results["primary_verdict"] = "PAPER" if passed else "REJECT"

    lines = [
        "# Historical SEC Form 4 Insider Cluster-Buy Study (Prompt 18A / `2026-12-08-pm-a`)",
        "",
        f"- Generated: `{dt.date.today().isoformat()}`",
        f"- Dataset: `{n_total}` open-market code-`P` buys (`{n_10b5}` flagged `10b5-1` excluded, `{n_opp}` opportunistic `>= $25k`), `{len(bars_map)}` tickers with daily bars.",
        "- Causality: entry at next session Open **strictly after** SEC `filing_date` (never `txn_date`).",
        f"- Split: Dev `< {HOLDOUT_START}` vs Locked Holdout `>= {HOLDOUT_START}`.",
        "",
        "## Primary & Sensitivity Results (`2 bps/side`)",
        _md_table(
            ["Variant", "Dev N", "Dev Ret", "Dev Exc vs SPY", "Dev PF", "HO N", "HO Ret", "HO Exc vs SPY", "HO PF", "Port SR (D/H)", "DSR(200)"],
            rows_2bp,
        ),
        "",
        "## Cost Stress (`5 bps/side`) & MC Trade-DD",
        _md_table(["Variant", "Dev N", "Dev Ret", "Dev PF", "HO N", "HO Ret", "HO PF", "Dev MC p95 DD"], rows_5bp),
        "",
        "## Matched Random-Entry Control (Primary `cluster_250k_20d_filt`, 1,000 draws)",
        f"- Realized mean net trade return: `{prim_mean:+.2f}%` vs random same-ticker 20d entry `{rand_avg:+.2f}%` (empirical `p = {prim_p:.4f}`).",
        "",
        f"## Verdict on `2026-12-08-pm-a`: **{results['primary_verdict']}**",
        f"- Dev: N=`{p_rec['dev_2bp']['n']}`, mean=`{p_rec['dev_2bp']['mean_ret_pct']:+.2f}%`, exc=`{p_rec['dev_2bp']['mean_exc_pct']:+.2f}%`, PF=`{p_rec['dev_2bp']['pf']:.2f}`, port SR=`{p_rec['port_dev_sr']:+.2f}`.",
        f"- Holdout: N=`{p_rec['ho_2bp']['n']}`, mean=`{p_rec['ho_2bp']['mean_ret_pct']:+.2f}%`, exc=`{p_rec['ho_2bp']['mean_exc_pct']:+.2f}%`, PF=`{p_rec['ho_2bp']['pf']:.2f}`, port SR=`{p_rec['port_ho_sr']:+.2f}`.",
        f"- DSR(200) = `{next(r['dsr'] for r in p_rec['dsr'] if r['n_trials']==200):.3f}`.",
        "",
    ]

    (OUT_DIR / "report.md").write_text("\n".join(lines))
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2))
    print(f"Wrote {OUT_DIR / 'report.md'}")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
