"""Retroactive overfitting audit (CSCV PBO, Hansen SPA / White RC, DSR sensitivity, Locked Holdout).

Evaluates all 11 currently deployed strategies in deployments.json plus the Dec 14 near-misses
across their screened symbol pools on frozen rules (zero re-tuning).
Dev period: <= 2024-12-31. Locked Holdout: 2025-01-01 .. 2026-12-24.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from alpaca.data.enums import Adjustment, DataFeed
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from dotenv import load_dotenv

from trader import strategies  # noqa: F401
from trader.backtest import run_backtest, split_locked
from trader.bars import MARKET_TZ, validate_bars
from trader.cef import CEF_UNIVERSE
from trader.report import UNIVERSES
from trader.strategy import REGISTRY, target_positions
from trader.verifier import cscv_pbo, dsr_sensitivity, hansen_spa_test

CACHE_DIR = Path("data/cache/audit_bars")
OUT_DIR = Path("reports/overfit_audit")
HOLDOUT_START = "2025-01-01"
END_DATE = dt.date(2026, 12, 24)

# Target pools matching how each strategy was screened
ORB_POOL = list(dict.fromkeys(list(UNIVERSES["core"]) + ["TSLA", "NVDA", "AMD", "AAPL", "MSFT", "AMZN", "META", "GOOGL"]))
CORE_POOL = list(UNIVERSES["core"])
CEF_POOL = list(CEF_UNIVERSE)

AUDIT_ITEMS: list[dict[str, Any]] = [
    # Deployed (deployments.json)
    {"strategy": "orb", "symbol": "TSLA", "deployed": True, "pool": ORB_POOL, "cost_bps": 2.0, "start": dt.date(2020, 1, 1)},
    {"strategy": "monday_intraday", "symbol": "QQQ", "deployed": True, "pool": CORE_POOL, "cost_bps": 2.0, "start": dt.date(2020, 1, 1)},
    {"strategy": "turn_of_month", "symbol": "DIA", "deployed": True, "pool": CORE_POOL, "cost_bps": 2.0, "start": dt.date(2016, 1, 1)},
    {"strategy": "turn_of_month", "symbol": "XLV", "deployed": True, "pool": CORE_POOL, "cost_bps": 2.0, "start": dt.date(2016, 1, 1)},
    {"strategy": "rsi2_swing", "symbol": "XLI", "deployed": True, "pool": CORE_POOL, "cost_bps": 2.0, "start": dt.date(2016, 1, 1)},
    {"strategy": "rsi2_swing", "symbol": "SPY", "deployed": True, "pool": CORE_POOL, "cost_bps": 2.0, "start": dt.date(2016, 1, 1)},
    {"strategy": "cef_discount", "symbol": "CSQ", "deployed": True, "pool": CEF_POOL, "cost_bps": 2.0, "start": dt.date(2016, 1, 1)},
    {"strategy": "cef_discount", "symbol": "ETV", "deployed": True, "pool": CEF_POOL, "cost_bps": 2.0, "start": dt.date(2016, 1, 1)},
    {"strategy": "cef_discount", "symbol": "BST", "deployed": True, "pool": CEF_POOL, "cost_bps": 2.0, "start": dt.date(2016, 1, 1)},
    {"strategy": "cef_discount", "symbol": "PDI", "deployed": True, "pool": CEF_POOL, "cost_bps": 2.0, "start": dt.date(2016, 1, 1)},
    {"strategy": "cef_discount", "symbol": "PTY", "deployed": True, "pool": CEF_POOL, "cost_bps": 2.0, "start": dt.date(2016, 1, 1)},
    # Dec 14 near-misses (passed basic PAPER gate, stopped by verifier dev stage)
    {"strategy": "stockbond_corr_trend", "symbol": "SMH", "deployed": False, "pool": CORE_POOL, "cost_bps": 2.0, "start": dt.date(2016, 1, 1)},
    {"strategy": "nagel_sector_reversal", "symbol": "QQQ", "deployed": False, "pool": CORE_POOL, "cost_bps": 2.0, "start": dt.date(2016, 1, 1)},
    {"strategy": "macro_ibs_daily", "symbol": "TLT", "deployed": False, "pool": CORE_POOL, "cost_bps": 2.0, "start": dt.date(2016, 1, 1)},
    {"strategy": "macro_ibs_daily", "symbol": "XLI", "deployed": False, "pool": CORE_POOL, "cost_bps": 2.0, "start": dt.date(2016, 1, 1)},
]


def _get_client() -> StockHistoricalDataClient:
    for p in (Path(".env"), Path.home() / "data/trading-agent/.env"):
        if p.exists():
            load_dotenv(p, override=False)
    key = os.getenv("ALPACA_API_KEY", "")
    sec = os.getenv("ALPACA_SECRET_KEY", "")
    if not key or not sec:
        raise RuntimeError("Alpaca keys unavailable")
    return StockHistoricalDataClient(key, sec)


def fetch_or_load_bars(
    client: StockHistoricalDataClient | None,
    symbol: str,
    timeframe: str,
    start_date: dt.date,
) -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{symbol}_{timeframe}_{start_date.isoformat()}.pkl.gz"
    if cache_path.exists():
        df = pd.read_pickle(cache_path)
        df.attrs["symbol"] = symbol
        df.attrs["session"] = "rth"
        return df

    # Fast local resample from already-cached 1m SIP npz (QQQ, SPY, DIA, IWM)
    npz_1m = Path("data/cache/etf_1m") / f"{symbol}_1m_sip.npz"
    if npz_1m.exists():
        d = np.load(npz_1m)
        ts_raw = d["ts_ns"]
        unit = "ns" if int(ts_raw[0]) > 10**17 else "us"
        idx = pd.to_datetime(ts_raw, unit=unit, utc=True).tz_convert(MARKET_TZ)
        df1 = pd.DataFrame(
            {"Open": d["open"], "High": d["high"], "Low": d["low"], "Close": d["close"], "Volume": d["volume"]},
            index=idx,
        )
        times = df1.index.time
        df1 = df1[(times >= dt.time(9, 30)) & (times < dt.time(16, 0))]
        df1 = df1[df1.index.date >= start_date]
        rule = "1D" if timeframe == "1d" else "5min"
        df = df1.resample(rule).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
        df = validate_bars(df)
        df.to_pickle(cache_path)
        df.attrs["symbol"] = symbol
        df.attrs["session"] = "rth"
        print(f"[local-1m] {symbol} {timeframe}: {len(df):,} bars", flush=True)
        return df

    if client is None:
        raise FileNotFoundError(f"Missing cache {cache_path} and no Alpaca client")

    tf = TimeFrame(1, TimeFrameUnit.Day) if timeframe == "1d" else TimeFrame(5, TimeFrameUnit.Minute)
    t0 = time.monotonic()
    chunks = []
    if timeframe == "1d":
        req = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=tf,
            start=dt.datetime(start_date.year, start_date.month, start_date.day, tzinfo=dt.timezone.utc),
            end=dt.datetime(END_DATE.year, END_DATE.month, END_DATE.day, 23, 59, tzinfo=dt.timezone.utc),
            feed=DataFeed.SIP,
            adjustment=Adjustment.ALL,
        )
        raw = client.get_stock_bars(req).df
        if not raw.empty:
            chunks.append(raw.xs(symbol, level="symbol"))
    else:
        # 2-year chunks for 5m bars
        cur = start_date
        while cur <= END_DATE:
            nxt = min(dt.date(cur.year + 2, 1, 1) - dt.timedelta(days=1), END_DATE)
            req = StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=tf,
                start=dt.datetime(cur.year, cur.month, cur.day, tzinfo=dt.timezone.utc),
                end=dt.datetime(nxt.year, nxt.month, nxt.day, 23, 59, tzinfo=dt.timezone.utc),
                feed=DataFeed.SIP,
                adjustment=Adjustment.ALL,
            )
            raw = client.get_stock_bars(req).df
            if not raw.empty:
                chunks.append(raw.xs(symbol, level="symbol"))
            cur = nxt + dt.timedelta(days=1)

    if not chunks:
        raise RuntimeError(f"No bars for {symbol} {timeframe}")
    df = pd.concat(chunks).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df = df.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"})[
        ["Open", "High", "Low", "Close", "Volume"]
    ]
    df = df.tz_convert(MARKET_TZ)
    if timeframe != "1d":
        times = df.index.time
        df = df[(times >= dt.time(9, 30)) & (times < dt.time(16, 0))]
    df = validate_bars(df.dropna())
    df.to_pickle(cache_path)
    df.attrs["symbol"] = symbol
    df.attrs["session"] = "rth"
    print(f"[fetch] {symbol} {timeframe}: {len(df):,} bars ({time.monotonic() - t0:.1f}s)", flush=True)
    return df


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch-only", action="store_true")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    client = None if args.offline else _get_client()

    # Collect unique (symbol, timeframe, start) pairs to fetch/cache
    needed: dict[tuple[str, str, dt.date], None] = {}
    for item in AUDIT_ITEMS:
        spec = REGISTRY[item["strategy"]]
        for sym in item["pool"]:
            needed[(sym, spec.timeframe, item["start"])] = None

    bars_cache: dict[tuple[str, str, dt.date], pd.DataFrame] = {}
    missing_jobs: list[tuple[str, str, dt.date]] = []
    for sym, tf, st in sorted(needed):
        cache_path = CACHE_DIR / f"{sym}_{tf}_{st.isoformat()}.pkl.gz"
        npz_1m = Path("data/cache/etf_1m") / f"{sym}_1m_sip.npz"
        if cache_path.exists() or npz_1m.exists():
            bars_cache[(sym, tf, st)] = fetch_or_load_bars(None, sym, tf, st)
        else:
            missing_jobs.append((sym, tf, st))

    if missing_jobs and not args.offline:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = {
                pool.submit(fetch_or_load_bars, _get_client(), sym, tf, st): (sym, tf, st)
                for sym, tf, st in missing_jobs
            }
            for fut in as_completed(futs):
                key = futs[fut]
                try:
                    bars_cache[key] = fut.result()
                except Exception as ex:
                    print(f"[warn] skip {key[0]} {key[1]}: {ex}", flush=True)

    if args.fetch_only:
        print(f"Cached {len(bars_cache)}/{len(needed)} bar series.")
        return 0

    if args.offline:
        import trader.data as _tdata

        def _offline_load_bars(symbol: str, timeframe: str, days: int, *a, **kw) -> pd.DataFrame:
            for (s, tf, _), df in bars_cache.items():
                if s == symbol.upper() and tf == timeframe:
                    return df
            raise FileNotFoundError(f"Offline cache missing {symbol} {timeframe}")

        _tdata.load_bars = _offline_load_bars

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Evaluate each unique (strategy, pool_key) once to get the T x K return matrices
    pool_cache: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
    for item in AUDIT_ITEMS:
        strat_name = item["strategy"]
        pool_tuple = tuple(item["pool"])
        key = (strat_name, pool_tuple)
        if key in pool_cache:
            continue

        spec = REGISTRY[strat_name]
        dev_rets: dict[str, pd.Series] = {}
        ho_rets: dict[str, pd.Series] = {}
        dev_res_map: dict[str, Any] = {}
        ho_res_map: dict[str, Any] = {}

        for sym in pool_tuple:
            b = bars_cache.get((sym, spec.timeframe, item["start"]))
            if b is None or len(b) < 250:
                continue
            try:
                dev_b, ho_b = split_locked(b, HOLDOUT_START)
                full_tgt = target_positions(spec, b)
                d_res = run_backtest(spec, dev_b, cost_bps=item["cost_bps"], target=full_tgt.loc[dev_b.index])
                h_res = run_backtest(spec, ho_b, cost_bps=item["cost_bps"], target=full_tgt.loc[ho_b.index])
                dev_res_map[sym] = d_res
                ho_res_map[sym] = h_res
                dev_rets[sym] = d_res.daily_returns.copy()
                ho_rets[sym] = h_res.daily_returns.copy()
            except Exception as ex:
                print(f"[warn] backtest failed {strat_name}/{sym}: {ex}", flush=True)

        # Align daily return matrices on normalized date index
        def _align(dmap: dict[str, pd.Series]) -> pd.DataFrame:
            norm = {}
            for s, ser in dmap.items():
                tmp = ser.copy()
                tmp.index = pd.to_datetime(tmp.index.date)
                tmp = tmp[~tmp.index.duplicated(keep="last")]
                norm[s] = tmp
            return pd.DataFrame(norm).sort_index().fillna(0.0)

        dev_mat = _align(dev_rets)
        ho_mat = _align(ho_rets)

        cscv = cscv_pbo(dev_mat, n_blocks=16)
        spa = hansen_spa_test(dev_mat, n_bootstrap=1000, avg_block_len=5.0, seed=42)

        # Holdout rank of every symbol by holdout Sharpe
        ho_ranked = sorted(ho_res_map.keys(), key=lambda s: ho_res_map[s].sharpe, reverse=True)
        ho_rank_map = {s: f"{i + 1}/{len(ho_ranked)}" for i, s in enumerate(ho_ranked)}

        pool_cache[key] = {
            "dev_mat": dev_mat,
            "ho_mat": ho_mat,
            "dev_res": dev_res_map,
            "ho_res": ho_res_map,
            "cscv": cscv,
            "spa": spa,
            "ho_rank": ho_rank_map,
            "pool_size": len(dev_res_map),
        }

    # Honest empirical trial count estimate from repo + Dec 14-25 logs
    # 89 tested ideas in repo ideas.json + ~118 Dec 14-25 backtested ideas ≈ 200 strategies (~1000+ strategy x symbol pairs)
    rows = []
    print("\n" + "=" * 128)
    print("RETROACTIVE OVERFIT AUDIT — Dev <= 2024-12-31 | Locked Holdout = 2025-01-01..2026-12-24 (2 bps/side, frozen code)")
    print("=" * 128)
    hdr = (
        f"{'Idea (strat/sym)':<28} {'Dep':<4} {'DevSR':>6} {'DSR50':>6} {'DSR200':>6} {'DSR1k':>6} "
        f"{'SR0_200':>7} {'PBO%':>6} {'SPA%':>6} {'RC%':>5} {'HO_SR':>6} {'HO_PF':>6} {'HO_Tr':>5} {'HO_Rnk':>7} {'Gate':<10}"
    )
    print(hdr)
    print("-" * len(hdr))

    for item in AUDIT_ITEMS:
        strat_name = item["strategy"]
        sym = item["symbol"]
        key = (strat_name, tuple(item["pool"]))
        p = pool_cache[key]
        d_res = p["dev_res"][sym]
        h_res = p["ho_res"][sym]
        cscv = p["cscv"]
        spa = p["spa"]

        # DSR sensitivity at N = 50 / 200 / 1000
        ladder = {r["n_trials"]: r for r in dsr_sensitivity(d_res.daily_returns, trial_counts=(50, 200, 1000))}
        dsr50 = ladder[50]["dsr"]
        dsr200 = ladder[200]["dsr"]
        dsr1000 = ladder[1000]["dsr"]
        sr0_50 = ladder[50]["luck_sharpe_ann"]
        sr0_200 = ladder[200]["luck_sharpe_ann"]
        sr0_1000 = ladder[1000]["luck_sharpe_ann"]

        pbo_pct = cscv.pbo * 100.0
        spa_pct = spa.spa_beats_luck_pct
        rc_pct = spa.rc_beats_luck_pct
        ho_rk = p["ho_rank"][sym]

        # Strict gate check: DSR(200) >= 0.95, PBO < 15% (strict) / < 20% (pragmatic), SPA > 95%, HO Sharpe >= 0.50, HO PF >= 1.20
        fails = []
        if dsr200 < 0.95:
            fails.append(f"DSR200={dsr200:.2f}")
        if pbo_pct > 15.0:
            fails.append(f"PBO={pbo_pct:.1f}%")
        if spa_pct <= 95.0:
            fails.append(f"SPA={spa_pct:.1f}%")
        if h_res.sharpe < 0.50:
            fails.append(f"HO_SR={h_res.sharpe:.2f}")
        if h_res.profit_factor < 1.20:
            fails.append(f"HO_PF={h_res.profit_factor:.2f}")

        if not fails:
            gate = "PASS"
        elif len(fails) == 1 and pbo_pct <= 20.0 and h_res.sharpe >= 0.50 and h_res.profit_factor >= 1.20:
            gate = "MARGINAL"
        else:
            gate = "FAIL"

        flag = "LIVE!" if item["deployed"] else "near"
        print(
            f"{strat_name + '/' + sym:<28} {flag:<4} {d_res.sharpe:+6.2f} {dsr50:6.3f} {dsr200:6.3f} {dsr1000:6.3f} "
            f"{sr0_200:7.2f} {pbo_pct:5.1f}% {spa_pct:5.1f}% {rc_pct:4.1f}% {h_res.sharpe:+6.2f} {h_res.profit_factor:6.2f} "
            f"{h_res.trades:5d} {ho_rk:>7} {gate:<10}"
        )
        rows.append(
            {
                "strategy": strat_name,
                "symbol": sym,
                "deployed": item["deployed"],
                "pool_size": p["pool_size"],
                "dev_start": str(d_res.start.date()),
                "dev_end": str(d_res.end.date()),
                "dev_days": len(d_res.daily_returns),
                "dev_sharpe": round(d_res.sharpe, 3),
                "dev_ret_pct": round(d_res.return_pct, 2),
                "dev_trades": d_res.trades,
                "dsr_50": dsr50,
                "dsr_200": dsr200,
                "dsr_1000": dsr1000,
                "sr0_50": sr0_50,
                "sr0_200": sr0_200,
                "sr0_1000": sr0_1000,
                "pbo_pct": round(pbo_pct, 1),
                "pbo_blocks": cscv.n_blocks,
                "pbo_med_oos_rank_pct": cscv.median_oos_rank_pct,
                "spa_beats_luck_pct": spa_pct,
                "rc_beats_luck_pct": rc_pct,
                "spa_best_variant": spa.best_variant,
                "ho_sharpe": round(h_res.sharpe, 3),
                "ho_ret_pct": round(h_res.return_pct, 2),
                "ho_pf": round(h_res.profit_factor, 2),
                "ho_trades": h_res.trades,
                "ho_rank": ho_rk,
                "gate": gate,
                "fails": fails,
            }
        )

    (OUT_DIR / "audit_results.json").write_text(json.dumps(rows, indent=2))
    print(f"\nSaved -> {OUT_DIR / 'audit_results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
