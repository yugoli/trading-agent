"""Market-wide Small/Mid-Cap SEC Form 4 Insider Cluster-Buy Study (33 cached Form 345 zips, 2018q1-2026q1).

Phases:
  --extract-only   Parse all cached `data/cache/form345_zips/*_form345.zip` (100% offline) -> `data/form4_smallcap_events.csv`
  --fetch-bars     Download/cache daily OHLCV for unique candidate tickers via yfinance (chunks of 50)
  --simulate-only  Run causal backtest + survivorship audit + random control -> `reports/form4_smallcap/report.md`
  (default: run all 3 phases sequentially)

Strictly zero-lookahead:
  - Signal date = exact SEC `FILING_DATE`
  - Entry = next trading session Open STRICTLY AFTER `filing_date`
  - Liquidity/size gate (`ADV20 = median(Close*Volume, 20)`) computed strictly on bars <= `filing_date`
  - Excludes pure 10%-owner-only filings, 10b5-1 flagged buys, funds/ETFs/trusts, price < $5, and routine buyers.
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import math
import re
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trader import strategies  # noqa: F401
from trader.verifier import dsr_sensitivity, fold_sharpes, monte_carlo_trade_dd

ZIPS_DIR = Path("data/cache/form345_zips")
EVENTS_CSV = Path("data/form4_smallcap_events.csv")
AUDIT_CACHE = Path("data/cache/audit_bars")
F4_CACHE = Path("data/cache/form4_bars")
BARS_CACHE = Path("data/cache/form4_smallcap_bars")
OUT_DIR = Path("reports/form4_smallcap")
HOLDOUT_START = "2025-01-01"

TICKER_RE = re.compile(r"^[A-Z]{1,5}$")
EXCLUDE_NAME_RE = re.compile(
    r"\b(FUND|TRUST|ETF|INCOME|MUNICIPAL|BOND|PORTFOLIO|INVESTMENT CO|SERIES|NOTES|DEBENTURE)\b|\bL\.?P\.?$",
    re.IGNORECASE,
)
OFFICER_TITLE_RE = re.compile(
    r"\b(CEO|CFO|COO|CTO|CMO|CIO|CRO|PRESIDENT|PRES\.?|CHIEF|OFFICER|EVP|SVP|VP|VICE PRESIDENT|GENERAL COUNSEL|TREASURER|SECRETARY|CONTROLLER|PRINCIPAL)\b",
    re.IGNORECASE,
)


def _read_tsv(zf: zipfile.ZipFile, name: str, usecols: list[str]) -> pd.DataFrame:
    want = {u.upper() for u in usecols}
    with zf.open(name) as fh:
        df = pd.read_csv(
            io.BytesIO(fh.read()),
            sep="\t",
            dtype=str,
            low_memory=False,
            usecols=lambda c: c.upper() in want,
        )
    df.columns = [c.upper() for c in df.columns]
    return df


def _classify_roles(rel: str, title: str) -> tuple[bool, bool, bool]:
    """Return (is_officer, is_director, is_ten_pct_only)."""
    r = (rel or "").upper()
    t = (title or "").strip()
    is_off = ("OFFICER" in r) or bool(t and t.upper() != "NAN" and OFFICER_TITLE_RE.search(t))
    is_dir = "DIRECTOR" in r
    is_10 = ("TENPERCENT" in r) or ("10%" in r)
    return is_off, is_dir, (is_10 and not is_off and not is_dir)


def extract_events() -> pd.DataFrame:
    zips = sorted(ZIPS_DIR.glob("*_form345.zip"))
    if not zips:
        raise FileNotFoundError(f"no cached zips found in {ZIPS_DIR}")
    print(f"[phase 1] Parsing {len(zips)} cached Form 345 zips...", flush=True)
    t0 = time.monotonic()

    chunks: list[pd.DataFrame] = []
    for zp in zips:
        with zipfile.ZipFile(zp) as zf:
            names = {n.upper(): n for n in zf.namelist()}
            if not {"SUBMISSION.TSV", "NONDERIV_TRANS.TSV", "REPORTINGOWNER.TSV"} <= set(names):
                continue
            sub = _read_tsv(
                zf,
                names["SUBMISSION.TSV"],
                ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERNAME", "ISSUERTRADINGSYMBOL", "AFF_10B5_ONE"],
            )
            sub["DOCUMENT_TYPE"] = sub["DOCUMENT_TYPE"].fillna("").str.strip().str.upper()
            sub = sub[sub["DOCUMENT_TYPE"] == "4"].copy()
            sub["TICKER"] = sub["ISSUERTRADINGSYMBOL"].fillna("").str.strip().str.upper()
            sub = sub[sub["TICKER"].str.match(TICKER_RE, na=False)].copy()
            sub["ISSUERNAME"] = sub["ISSUERNAME"].fillna("").str.strip()
            sub = sub[~sub["ISSUERNAME"].str.contains(EXCLUDE_NAME_RE, na=False)].copy()
            if "AFF_10B5_ONE" in sub.columns:
                aff = sub["AFF_10B5_ONE"].fillna("").str.strip().str.lower()
                sub = sub[~aff.isin({"1", "true"})].copy()
            if sub.empty:
                continue

            ndt = _read_tsv(
                zf,
                names["NONDERIV_TRANS.TSV"],
                ["ACCESSION_NUMBER", "TRANS_CODE", "TRANS_ACQUIRED_DISP_CD", "TRANS_SHARES", "TRANS_PRICEPERSHARE"],
            )
            ndt = ndt[ndt["ACCESSION_NUMBER"].isin(set(sub["ACCESSION_NUMBER"]))].copy()
            ndt["TRANS_CODE"] = ndt["TRANS_CODE"].fillna("").str.strip().str.upper()
            ndt["TRANS_ACQUIRED_DISP_CD"] = ndt["TRANS_ACQUIRED_DISP_CD"].fillna("").str.strip().str.upper()
            ndt = ndt[(ndt["TRANS_CODE"] == "P") & (ndt["TRANS_ACQUIRED_DISP_CD"] == "A")].copy()
            if ndt.empty:
                continue
            ndt["shares"] = pd.to_numeric(ndt["TRANS_SHARES"], errors="coerce")
            ndt["price"] = pd.to_numeric(ndt["TRANS_PRICEPERSHARE"], errors="coerce")
            ndt = ndt[(ndt["shares"] > 0) & (ndt["price"] >= 5.0)].copy()
            ndt["dollars"] = ndt["shares"] * ndt["price"]
            ndt = ndt[ndt["dollars"] >= 25_000.0].copy()
            if ndt.empty:
                continue
            # Aggregate multiple code-P lines per accession number into total buy dollars
            ndt_agg = ndt.groupby("ACCESSION_NUMBER", as_index=False)["dollars"].sum()

            own = _read_tsv(
                zf,
                names["REPORTINGOWNER.TSV"],
                ["ACCESSION_NUMBER", "RPTOWNERNAME", "RPTOWNER_RELATIONSHIP", "RPTOWNER_TITLE"],
            )
            own = own[own["ACCESSION_NUMBER"].isin(set(ndt_agg["ACCESSION_NUMBER"]))].drop_duplicates(
                subset=["ACCESSION_NUMBER"], keep="first"
            )

            m = ndt_agg.merge(sub[["ACCESSION_NUMBER", "FILING_DATE", "TICKER"]], on="ACCESSION_NUMBER", how="inner").merge(
                own[["ACCESSION_NUMBER", "RPTOWNERNAME", "RPTOWNER_RELATIONSHIP", "RPTOWNER_TITLE"]],
                on="ACCESSION_NUMBER",
                how="left",
            )
            chunks.append(m)

    all_buys = pd.concat(chunks, ignore_index=True)
    all_buys["filing_dt"] = pd.to_datetime(all_buys["FILING_DATE"], errors="coerce")
    all_buys = all_buys.dropna(subset=["filing_dt"]).copy()
    all_buys["insider"] = all_buys["RPTOWNERNAME"].fillna("UNKNOWN").str.upper().str.strip()

    # Role classification (exclude pure 10%-owner-only filings)
    roles = [
        _classify_roles(str(rel), str(ttl))
        for rel, ttl in zip(all_buys["RPTOWNER_RELATIONSHIP"], all_buys["RPTOWNER_TITLE"])
    ]
    all_buys["is_officer"] = [x[0] for x in roles]
    all_buys["is_director"] = [x[1] for x in roles]
    all_buys["ten_pct_only"] = [x[2] for x in roles]
    raw_count = len(all_buys)
    all_buys = all_buys[~all_buys["ten_pct_only"] & (all_buys["is_officer"] | all_buys["is_director"])].copy()
    print(
        f"  raw code-P (>=$25k, px>=$5, non-fund): {raw_count:,} -> officer/director only: {len(all_buys):,} "
        f"({all_buys['TICKER'].nunique():,} tickers, {time.monotonic() - t0:.1f}s)",
        flush=True,
    )

    # Causally mark opportunistic (non-routine): same (ticker, insider, month) in < 2 prior years
    all_buys = all_buys.sort_values(["filing_dt", "TICKER", "insider"]).reset_index(drop=True)
    all_buys["year"] = all_buys["filing_dt"].dt.year
    all_buys["month"] = all_buys["filing_dt"].dt.month
    seen_ym: dict[tuple[str, str, int], set[int]] = defaultdict(set)
    opp = np.zeros(len(all_buys), dtype=bool)
    for idx, (tk, ins, yr, mo) in enumerate(
        zip(all_buys["TICKER"], all_buys["insider"], all_buys["year"], all_buys["month"])
    ):
        k = (tk, ins, int(mo))
        prior = {y for y in seen_ym[k] if y < int(yr)}
        opp[idx] = len(prior) < 2
        seen_ym[k].add(int(yr))
    all_buys = all_buys[opp].copy()
    print(f"  opportunistic buys: {len(all_buys):,}", flush=True)

    # Build candidate cluster events per ticker (trailing 5 calendar days, 15d cooldown per ticker per pool)
    event_rows: list[dict[str, Any]] = []
    for tk, grp in all_buys.groupby("TICKER", sort=True):
        if len(grp) < 2:
            continue
        dts = grp["filing_dt"].to_numpy()
        ins_list = grp["insider"].tolist()
        dol_arr = grp["dollars"].to_numpy(dtype=np.float64)
        off_arr = grp["is_officer"].to_numpy(dtype=bool)
        # Convert datetime64 to integer days since epoch for fast sliding window
        day_nums = dts.astype("datetime64[D]").astype(np.int64)

        last_fired = {"3ins_250k": -10**9, "2ins_500k": -10**9, "2off_250k": -10**9}
        for i in range(len(grp)):
            d_i = int(day_nums[i])
            j = i
            while j > 0 and (d_i - int(day_nums[j - 1])) <= 5:
                j -= 1
            if i == j:
                continue
            win_ins = set(ins_list[j : i + 1])
            n_ins = len(win_ins)
            if n_ins < 2:
                continue
            tot_dol = float(dol_arr[j : i + 1].sum())
            win_off = {ins_list[k] for k in range(j, i + 1) if off_arr[k]}
            n_off = len(win_off)

            hit_a = n_ins >= 3 and tot_dol >= 250_000.0 and (d_i - last_fired["3ins_250k"]) > 15
            hit_b = n_ins >= 2 and tot_dol >= 500_000.0 and (d_i - last_fired["2ins_500k"]) > 15
            hit_c = n_off >= 2 and tot_dol >= 250_000.0 and (d_i - last_fired["2off_250k"]) > 15
            if not (hit_a or hit_b or hit_c):
                continue
            if hit_a:
                last_fired["3ins_250k"] = d_i
            if hit_b:
                last_fired["2ins_500k"] = d_i
            if hit_c:
                last_fired["2off_250k"] = d_i
            event_rows.append(
                {
                    "filing_date": pd.Timestamp(dts[i]).strftime("%Y-%m-%d"),
                    "ticker": tk,
                    "n_insiders": n_ins,
                    "n_officers": n_off,
                    "dollars": round(tot_dol, 2),
                    "pool_3ins_250k": int(hit_a),
                    "pool_2ins_500k": int(hit_b),
                    "pool_2off_250k": int(hit_c),
                }
            )

    events_df = pd.DataFrame(event_rows).sort_values(["filing_date", "ticker"]).reset_index(drop=True)
    EVENTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    events_df.to_csv(EVENTS_CSV, index=False)
    yr_counts = pd.to_datetime(events_df["filing_date"]).dt.year.value_counts().sort_index().to_dict()
    print(
        f"[phase 1] Wrote {len(events_df):,} cluster events across {events_df['ticker'].nunique():,} tickers -> {EVENTS_CSV}",
        flush=True,
    )
    print(f"  by year: {yr_counts}", flush=True)
    print(
        f"  pools: 3ins_250k={int(events_df['pool_3ins_250k'].sum())}, "
        f"2ins_500k={int(events_df['pool_2ins_500k'].sum())}, "
        f"2off_250k={int(events_df['pool_2off_250k'].sum())}",
        flush=True,
    )
    return events_df


def _existing_cache_path(sym: str) -> Path | None:
    for p in (
        AUDIT_CACHE / f"{sym}_1d_2016-01-01.pkl.gz",
        F4_CACHE / f"{sym}_1d.pkl.gz",
        BARS_CACHE / f"{sym}.pkl.gz",
    ):
        if p.exists():
            return p
    return None


def fetch_bars(events_df: pd.DataFrame, *, chunk_size: int = 50) -> dict[str, Any]:
    import yfinance as yf

    BARS_CACHE.mkdir(parents=True, exist_ok=True)
    tickers = sorted(set(events_df["ticker"].unique()) | {"IWM", "SPY"})
    todo = [t for t in tickers if _existing_cache_path(t) is None]
    already = len(tickers) - len(todo)
    print(f"[phase 2] {len(tickers)} unique tickers ({already} cached, {len(todo)} to fetch)...", flush=True)

    fetched = 0
    failed: list[str] = []
    t0 = time.monotonic()
    for start_i in range(0, len(todo), chunk_size):
        batch = todo[start_i : start_i + chunk_size]
        try:
            raw = yf.download(
                batch,
                start="2017-01-01",
                end="2026-12-25",
                auto_adjust=True,
                progress=False,
                group_by="ticker",
                threads=True,
            )
        except Exception as exc:
            print(f"  [warn] batch {start_i}..{start_i + len(batch)} failed: {exc}", flush=True)
            failed.extend(batch)
            continue

        for sym in batch:
            try:
                if len(batch) == 1:
                    df = raw.copy()
                elif isinstance(raw.columns, pd.MultiIndex) and sym in raw.columns.get_level_values(0):
                    df = raw[sym].copy()
                else:
                    failed.append(sym)
                    continue
                if df is None or df.empty or "Close" not in df.columns:
                    failed.append(sym)
                    continue
                df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
                if len(df) < 30:
                    failed.append(sym)
                    continue
                df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
                df = df[~df.index.duplicated(keep="last")].sort_index()
                df.to_pickle(BARS_CACHE / f"{sym}.pkl.gz")
                fetched += 1
            except Exception:
                failed.append(sym)
        if (start_i // chunk_size) % 4 == 0 or start_i + chunk_size >= len(todo):
            print(
                f"  batch {min(start_i + chunk_size, len(todo))}/{len(todo)} | ok={fetched} missing={len(failed)} ({time.monotonic() - t0:.1f}s)",
                flush=True,
            )
        time.sleep(0.3)

    meta = {
        "total_tickers": len(tickers),
        "cached_before": already,
        "fetched": fetched,
        "missing_count": len(failed),
        "missing_tickers": failed,
    }
    (BARS_CACHE / "_fetch_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[phase 2] Done: ok={already + fetched}/{len(tickers)}, missing={len(failed)} ({100.0 * len(failed) / max(len(tickers), 1):.1f}%)", flush=True)
    return meta


def _load_bars_map(tickers: list[str]) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for sym in tickers:
        p = _existing_cache_path(sym)
        if p is None:
            continue
        try:
            df = pd.read_pickle(p).copy()
            df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
            df = df[~df.index.duplicated(keep="last")].sort_index()
            if len(df) >= 30:
                out[sym] = df
        except Exception:
            continue
    return out


def _simulate_variant(
    events_df: pd.DataFrame,
    bars_map: dict[str, pd.DataFrame],
    iwm: pd.DataFrame,
    spy: pd.DataFrame,
    *,
    pool_col: str,
    adv_min: float,
    adv_max: float | None,
    hold_days: int,
    stop_pct: float,
    cost_bps_side: float,
    max_concurrent: int = 10,
) -> tuple[list[dict[str, Any]], pd.Series, int]:
    """Return (trades, daily_portfolio_returns, missing_bar_events_count)."""
    sub = events_df[events_df[pool_col] == 1]
    iwm_o, iwm_c = iwm["Open"], iwm["Close"]
    spy_o, spy_c = spy["Open"], spy["Close"]

    trades: list[dict[str, Any]] = []
    missing_events = 0
    active_until: list[pd.Timestamp] = []

    for _, row in sub.iterrows():
        tk = str(row["ticker"])
        fdate = pd.Timestamp(row["filing_date"])
        b = bars_map.get(tk)
        if b is None or b.empty:
            missing_events += 1
            continue
        # Trailing 20d ADV strictly on bars <= filing_date
        sig_i = int(b.index.searchsorted(fdate, side="right")) - 1
        if sig_i < 20:
            continue
        dv = (b["Close"].iloc[sig_i - 19 : sig_i + 1] * b["Volume"].iloc[sig_i - 19 : sig_i + 1]).to_numpy(dtype=float)
        adv20 = float(np.median(dv))
        if adv20 < adv_min:
            continue
        if adv_max is not None and adv20 > adv_max:
            continue

        # Entry strictly AFTER filing_date
        entry_i = sig_i + 1
        if entry_i >= len(b) - 1:
            continue
        entry_px = float(b["Open"].iloc[entry_i])
        if not math.isfinite(entry_px) or entry_px < 5.0:
            continue
        entry_dt = b.index[entry_i]

        end_i = min(entry_i + hold_days, len(b) - 1)
        exit_i = end_i
        reason = "time"
        stop_px = entry_px * (1.0 - stop_pct)
        for k in range(entry_i, end_i):
            if float(b["Close"].iloc[k]) <= stop_px:
                exit_i = min(k + 1, len(b) - 1)
                reason = "stop"
                break
        exit_dt = b.index[exit_i]
        exit_px = float(b["Open"].iloc[exit_i]) if reason == "stop" else float(b["Close"].iloc[exit_i])
        gross = exit_px / entry_px - 1.0
        net = gross - 2.0 * cost_bps_side / 10_000.0

        def _bench_ret(bdf: pd.DataFrame, bo: pd.Series, bc: pd.Series) -> float:
            bi = int(bdf.index.searchsorted(entry_dt, side="left"))
            bx = int(bdf.index.searchsorted(exit_dt, side="left"))
            if bi < len(bdf) and bx < len(bdf):
                return float(bc.iloc[bx] / bo.iloc[bi] - 1.0)
            return 0.0

        iwm_r = _bench_ret(iwm, iwm_o, iwm_c)
        spy_r = _bench_ret(spy, spy_o, spy_c)

        active_until = [d for d in active_until if d > entry_dt]
        taken = len(active_until) < max_concurrent
        if taken:
            active_until.append(exit_dt)

        trades.append(
            {
                "ticker": tk,
                "filing_date": fdate.strftime("%Y-%m-%d"),
                "entry_date": entry_dt.strftime("%Y-%m-%d"),
                "exit_date": exit_dt.strftime("%Y-%m-%d"),
                "adv20_m": round(adv20 / 1e6, 2),
                "dollars": float(row["dollars"]),
                "net_ret": net,
                "iwm_ret": iwm_r,
                "spy_ret": spy_r,
                "exc_iwm": net - iwm_r,
                "exc_spy": net - spy_r,
                "reason": reason,
                "taken": taken,
            }
        )

    # Equal-weight portfolio (1/max_concurrent per active taken position)
    daily_rets = pd.Series(0.0, index=spy.index, dtype=float)
    w = 1.0 / max(1, max_concurrent)
    for tr in trades:
        if not tr["taken"]:
            continue
        b = bars_map[tr["ticker"]]
        sub_c = b.loc[tr["entry_date"] : tr["exit_date"], "Close"].pct_change().dropna()
        if sub_c.empty:
            continue
        adj = sub_c.copy()
        adj.iloc[0] -= cost_bps_side / 10_000.0
        adj.iloc[-1] -= cost_bps_side / 10_000.0
        daily_rets = daily_rets.add(w * adj, fill_value=0.0)
    daily_rets = daily_rets.reindex(spy.index).fillna(0.0)
    return trades, daily_rets, missing_events


def _summarize(trades: list[dict[str, Any]], *, seed: int = 42) -> dict[str, Any]:
    n = len(trades)
    if n == 0:
        return {"n": 0, "mean_pct": 0.0, "med_pct": 0.0, "exc_iwm_pct": 0.0, "t_iwm": 0.0, "exc_spy_pct": 0.0, "t_spy": 0.0, "win_pct": 0.0, "pf": 0.0, "mc_p95_dd": 0.0}
    net = np.array([t["net_ret"] for t in trades], dtype=float)
    ei = np.array([t["exc_iwm"] for t in trades], dtype=float)
    es = np.array([t["exc_spy"] for t in trades], dtype=float)
    wins, losses = net[net > 0], -net[net < 0]
    pf = float(wins.sum() / losses.sum()) if losses.sum() > 0 else (99.9 if wins.sum() > 0 else 0.0)
    ti = float(math.sqrt(n) * ei.mean() / ei.std(ddof=1)) if n > 1 and ei.std(ddof=1) > 1e-12 else 0.0
    ts = float(math.sqrt(n) * es.mean() / es.std(ddof=1)) if n > 1 and es.std(ddof=1) > 1e-12 else 0.0
    mc = monte_carlo_trade_dd(net, n_sims=1000, seed=seed)
    return {
        "n": n,
        "mean_pct": round(float(net.mean() * 100.0), 2),
        "med_pct": round(float(np.median(net) * 100.0), 2),
        "exc_iwm_pct": round(float(ei.mean() * 100.0), 2),
        "t_iwm": round(ti, 2),
        "exc_spy_pct": round(float(es.mean() * 100.0), 2),
        "t_spy": round(ts, 2),
        "win_pct": round(float((net > 0).mean() * 100.0), 1),
        "pf": round(pf, 2),
        "mc_real_dd": mc.real_max_dd_pct,
        "mc_p95_dd": mc.p95_dd_pct,
    }


def _port_stats(s: pd.Series) -> dict[str, Any]:
    if len(s) < 5:
        return {"ann_ret_pct": 0.0, "sharpe": 0.0, "max_dd_pct": 0.0}
    arr = s.to_numpy(dtype=float)
    sd = float(arr.std(ddof=1))
    sr = float(math.sqrt(252.0) * arr.mean() / sd) if sd > 1e-12 else 0.0
    eq = np.cumprod(1.0 + np.clip(arr, -0.999, None))
    pk = np.maximum.accumulate(np.concatenate(([1.0], eq)))[1:]
    dd = float(np.max((pk - eq) / pk) * 100.0)
    return {
        "ann_ret_pct": round(float(arr.mean() * 252.0 * 100.0), 2),
        "sharpe": round(sr, 2),
        "max_dd_pct": round(dd, 2),
    }


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def simulate(events_df: pd.DataFrame) -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_tickers = sorted(set(events_df["ticker"].unique()) | {"IWM", "SPY"})
    bars_map = _load_bars_map(all_tickers)
    iwm = bars_map["IWM"]
    spy = bars_map["SPY"]

    missing_tickers = [t for t in all_tickers if t not in bars_map]
    miss_tk_pct = 100.0 * len(missing_tickers) / max(len(all_tickers), 1)
    miss_ev_total = int((~events_df["ticker"].isin(bars_map)).sum())
    miss_ev_pct = 100.0 * miss_ev_total / max(len(events_df), 1)
    print(
        f"[phase 3] Loaded {len(bars_map)}/{len(all_tickers)} tickers (missing {len(missing_tickers)} = {miss_tk_pct:.1f}%; "
        f"missing events {miss_ev_total}/{len(events_df)} = {miss_ev_pct:.1f}%)",
        flush=True,
    )

    variants = [
        ("smid_3ins_250k_20d", "pool_3ins_250k", 5e6, 150e6, 20, 0.10),
        ("smid_3ins_250k_60d", "pool_3ins_250k", 5e6, 150e6, 60, 0.15),
        ("smid_2ins_500k_20d", "pool_2ins_500k", 5e6, 150e6, 20, 0.10),
        ("smid_2ins_500k_60d", "pool_2ins_500k", 5e6, 150e6, 60, 0.15),
        ("smid_2off_250k_20d", "pool_2off_250k", 5e6, 150e6, 20, 0.10),
        ("allcap_3ins_250k_20d", "pool_3ins_250k", 5e6, None, 20, 0.10),
    ]

    rows_5bp = []
    rows_15bp = []
    results_variants: list[dict[str, Any]] = []
    primary_trades: list[dict[str, Any]] = []
    primary_missing = 0

    for idx, (vname, pool_col, amin, amax, hd, stp) in enumerate(variants):
        t5, dr5, miss_n = _simulate_variant(
            events_df, bars_map, iwm, spy,
            pool_col=pool_col, adv_min=amin, adv_max=amax,
            hold_days=hd, stop_pct=stp, cost_bps_side=5.0,
        )
        t15, dr15, _ = _simulate_variant(
            events_df, bars_map, iwm, spy,
            pool_col=pool_col, adv_min=amin, adv_max=amax,
            hold_days=hd, stop_pct=stp, cost_bps_side=15.0,
        )
        dev5 = [t for t in t5 if t["entry_date"] < HOLDOUT_START]
        ho5 = [t for t in t5 if t["entry_date"] >= HOLDOUT_START]
        dev15 = [t for t in t15 if t["entry_date"] < HOLDOUT_START]
        ho15 = [t for t in t15 if t["entry_date"] >= HOLDOUT_START]

        s_d5, s_h5 = _summarize(dev5), _summarize(ho5)
        s_d15, s_h15 = _summarize(dev15), _summarize(ho15)
        p_d5 = _port_stats(dr5.loc["2018-01-01":"2024-12-31"])
        p_h5 = _port_stats(dr5.loc[HOLDOUT_START:])
        p_h15 = _port_stats(dr15.loc[HOLDOUT_START:])
        folds = fold_sharpes(dr5.loc["2018-01-01":"2024-12-31"], k=5)
        pos_folds = sum(1 for f in folds if f > 0)
        dsr_list = dsr_sensitivity(dr5.loc["2018-01-01":"2024-12-31"], trial_counts=(200, 300))
        dsr200 = next(r["dsr"] for r in dsr_list if r["n_trials"] == 200)
        dsr300 = next(r["dsr"] for r in dsr_list if r["n_trials"] == 300)

        # Survivorship stress: assume missing events proportional to pool share; 50% of missing = -30% loss
        obs_tot = max(len(t5), 1)
        pool_tot = max(int((events_df[pool_col] == 1).sum()), 1)
        est_miss_rate = miss_n / pool_tot
        haircut_ret_pct = round(
            ((1.0 - est_miss_rate) * s_d5["mean_pct"] + est_miss_rate * (0.5 * (-30.0) + 0.5 * 0.0)), 2
        )

        # Gate check
        gate_pass = (
            p_d5["sharpe"] >= 0.5
            and pos_folds >= 4
            and dsr200 >= 0.95
            and p_h5["sharpe"] >= 0.5
            and s_h5["pf"] >= 1.2
            and s_h5["n"] >= 15
            and p_h15["sharpe"] > 0.0
            and haircut_ret_pct > 0.0
        )

        rec = {
            "variant": vname,
            "dev_5bp": s_d5,
            "ho_5bp": s_h5,
            "dev_15bp": s_d15,
            "ho_15bp": s_h15,
            "port_dev_5bp": p_d5,
            "port_ho_5bp": p_h5,
            "port_ho_15bp": p_h15,
            "folds": folds,
            "pos_folds": pos_folds,
            "dsr_200": dsr200,
            "dsr_300": dsr300,
            "est_missing_rate_pct": round(est_miss_rate * 100.0, 1),
            "surv_haircut_dev_pct": haircut_ret_pct,
            "gate": "PAPER" if gate_pass else "REJECT",
        }
        results_variants.append(rec)
        if idx == 0:
            primary_trades = t5
            primary_missing = miss_n

        rows_5bp.append([
            vname, s_d5["n"], f"{s_d5['mean_pct']:+.2f}%", f"{s_d5['exc_iwm_pct']:+.2f}% (t={s_d5['t_iwm']:+.2f})",
            f"{s_d5['pf']:.2f}", s_h5["n"], f"{s_h5['mean_pct']:+.2f}%", f"{s_h5['exc_iwm_pct']:+.2f}% (t={s_h5['t_iwm']:+.2f})",
            f"{s_h5['pf']:.2f}", f"{p_d5['sharpe']:+.2f}/{p_h5['sharpe']:+.2f}", f"{pos_folds}/5", f"{dsr200:.3f}", rec["gate"],
        ])
        rows_15bp.append([
            vname, f"{s_d15['mean_pct']:+.2f}%", f"{s_d15['pf']:.2f}",
            f"{s_h15['mean_pct']:+.2f}%", f"{s_h15['pf']:.2f}", f"{p_h15['sharpe']:+.2f}",
            f"{rec['est_missing_rate_pct']:.1f}%", f"{haircut_ret_pct:+.2f}%", f"{s_d5['mc_p95_dd']:.1f}%",
        ])

    # Random-entry control for primary variant (1,000 draws on exact same tickers & hold=20)
    rng = np.random.default_rng(42)
    rand_means: list[float] = []
    if primary_trades:
        for _ in range(1000):
            sample = []
            for tr in primary_trades:
                b = bars_map[tr["ticker"]]
                if len(b) < 25:
                    continue
                ri = int(rng.integers(0, len(b) - 21))
                sample.append(float(b["Close"].iloc[ri + 20] / b["Open"].iloc[ri] - 1.0) - 10.0 / 10_000.0)
            if sample:
                rand_means.append(float(np.mean(sample) * 100.0))
    prim_mean = round(float(np.mean([t["net_ret"] for t in primary_trades]) * 100.0), 2) if primary_trades else 0.0
    rand_avg = round(float(np.mean(rand_means)), 2) if rand_means else 0.0
    prim_p = round(float((np.sum(np.array(rand_means) >= prim_mean) + 1) / (len(rand_means) + 1)), 4) if rand_means else 1.0

    any_paper = any(v["gate"] == "PAPER" for v in results_variants)
    overall = "PAPER" if any_paper else "REJECT"

    summary = {
        "generated": dt.date.today().isoformat(),
        "events_total": int(len(events_df)),
        "tickers_total": len(all_tickers),
        "tickers_loaded": len(bars_map),
        "missing_ticker_pct": round(miss_tk_pct, 1),
        "missing_event_pct": round(miss_ev_pct, 1),
        "random_control": {"primary_mean_pct": prim_mean, "rand_mean_pct": rand_avg, "p_value": prim_p},
        "variants": results_variants,
        "overall_verdict": overall,
    }

    lines = [
        "# Market-Wide Small/Mid-Cap SEC Form 4 Cluster-Buy Study (2018q1–2026q1)",
        "",
        f"- Generated: `{summary['generated']}`",
        f"- Events extracted: `{len(events_df):,}` candidate clusters across `{len(all_tickers):,}` tickers (`33` cached Form 345 zips, officer/director opportunistic only, excludes pure 10% owners, 10b5-1, funds/trusts, price < $5).",
        f"- Causality: `ADV20` computed strictly on bars `<= filing_date`; entry next session Open **strictly after** `filing_date`.",
        f"- Survivorship audit: `{len(bars_map):,}/{len(all_tickers):,}` tickers loaded from Yahoo (`{miss_tk_pct:.1f}%` tickers / `{miss_ev_pct:.1f}%` events missing — delisted/acquired/renamed).",
        f"- Split: Dev `2018–2024` vs Locked Holdout `2025–2026` | Max `10` concurrent equal-weight positions.",
        "",
        "## Primary & Sensitivity Results (`5 bps/side` realistic small-cap baseline)",
        _md_table(
            ["Variant", "Dev N", "Dev Ret", "Dev Exc IWM (t)", "Dev PF", "HO N", "HO Ret", "HO Exc IWM (t)", "HO PF", "Port SR (D/H)", "Folds+", "DSR(200)", "Gate"],
            rows_5bp,
        ),
        "",
        "## Cost Stress (`15 bps/side`), Survivorship Haircut & MC Trade-DD",
        _md_table(
            ["Variant", "Dev 15bp", "Dev PF", "HO 15bp", "HO PF", "HO Port SR", "Est Miss%", "SurvAdj Dev%", "Dev MC p95 DD"],
            rows_15bp,
        ),
        "",
        "## Matched Random-Entry Control (`smid_3ins_250k_20d`, 1,000 draws, 5 bps/side)",
        f"- Realized mean net trade return: `{prim_mean:+.2f}%` vs random same-ticker 20d entry `{rand_avg:+.2f}%` (empirical `p = {prim_p:.4f}`).",
        "",
        "## Overall Verdict: **" + overall + "**",
        "",
        "Note: `SurvAdj Dev%` assumes 50% of missing/delisted tickers suffered `-30%` loss and 50% were neutral `0%` buyouts.",
        "",
    ]

    (OUT_DIR / "report.md").write_text("\n".join(lines))
    (OUT_DIR / "results.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote {OUT_DIR / 'report.md'}")
    print("\n".join(lines))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract-only", action="store_true")
    parser.add_argument("--fetch-bars", action="store_true")
    parser.add_argument("--simulate-only", action="store_true")
    args = parser.parse_args()

    if args.extract_only:
        extract_events()
        return 0
    if args.fetch_bars:
        events_df = pd.read_csv(EVENTS_CSV) if EVENTS_CSV.exists() else extract_events()
        fetch_bars(events_df)
        return 0
    if args.simulate_only:
        events_df = pd.read_csv(EVENTS_CSV)
        return simulate(events_df)

    events_df = extract_events()
    fetch_bars(events_df)
    return simulate(events_df)


if __name__ == "__main__":
    raise SystemExit(main())
