"""Backfill multi-year SEC EDGAR Form 4 open-market insider buys (code P) into data/form4_history.csv.

Uses SEC's official quarterly Insider Transactions Data Sets (`*_form345.zip`) covering ALL
Form 4 filings from 2018 Q1 through the latest published quarter — zero per-ticker filing cap,
exact `FILING_DATE` (strict causality), `TRANS_CODE == 'P'`, `TRANS_ACQUIRED_DISP_CODE == 'A'`,
and `AFF_10B5_ONE` (10b5-1 exclusion flag).

Run: .venv/bin/python scripts/backfill_form4.py
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import os
import time
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from dotenv import load_dotenv

from trader import strategies  # noqa: F401
from trader.market_feeds import DEFAULT_SEC_UA, _sec_pace
from trader.report import resolve_symbols

CACHE_DIR = Path("data/cache/form345_zips")
OUT_CSV = Path("data/form4_history.csv")
ZIP_URL_TMPL = "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{year}q{qtr}_form345.zip"
ZIP_URL_TMPL_FALLBACK = "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{year}q{qtr}_form345.zip"


def _headers() -> dict[str, str]:
    ua = os.getenv("SEC_USER_AGENT", "").strip() or DEFAULT_SEC_UA
    return {"User-Agent": ua, "Accept-Encoding": "gzip, deflate"}


def _download_zip(year: int, qtr: int) -> Path | None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{year}q{qtr}_form345.zip"
    if path.exists() and path.stat().st_size > 10_000:
        return path
    url = ZIP_URL_TMPL.format(year=year, qtr=qtr)
    headers = _headers()
    for attempt in range(3):
        try:
            _sec_pace(0.20)
            resp = requests.get(url, headers=headers, timeout=60.0)
            if resp.status_code == 200 and len(resp.content) > 10_000:
                path.write_bytes(resp.content)
                return path
            if resp.status_code == 404:
                return None
            if resp.status_code in (403, 429):
                time.sleep(2.0 * (attempt + 1))
                continue
        except Exception as exc:
            print(f"[warn] {year}q{qtr} attempt {attempt + 1} failed: {exc}", flush=True)
            time.sleep(1.5 * (attempt + 1))
    return None


def _read_tsv(zf: zipfile.ZipFile, name: str, usecols: list[str]) -> pd.DataFrame:
    with zf.open(name) as fh:
        raw = fh.read()
    df = pd.read_csv(
        io.BytesIO(raw),
        sep="\t",
        dtype=str,
        low_memory=False,
        usecols=lambda c: c.upper() in {u.upper() for u in usecols},
    )
    df.columns = [c.upper() for c in df.columns]
    return df


def _parse_quarter_zip(zip_path: Path, target_tickers: set[str] | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path) as zf:
        names = {n.upper(): n for n in zf.namelist()}
        if not {"SUBMISSION.TSV", "NONDERIV_TRANS.TSV", "REPORTINGOWNER.TSV"} <= set(names):
            print(f"[warn] {zip_path.name}: missing expected TSVs ({sorted(names)})", flush=True)
            return []

        sub = _read_tsv(
            zf,
            names["SUBMISSION.TSV"],
            ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERTRADINGSYMBOL", "AFF_10B5_ONE", "ISSUERCIK"],
        )
        # Keep Form 4 / 4/A (focus Form 4)
        sub["DOCUMENT_TYPE"] = sub["DOCUMENT_TYPE"].fillna("").str.strip().str.upper()
        sub = sub[sub["DOCUMENT_TYPE"] == "4"].copy()
        sub["ISSUERTRADINGSYMBOL"] = sub["ISSUERTRADINGSYMBOL"].fillna("").str.strip().str.upper()
        if target_tickers is not None:
            sub = sub[sub["ISSUERTRADINGSYMBOL"].isin(target_tickers)]
        if sub.empty:
            return []

        keep_acc = set(sub["ACCESSION_NUMBER"].dropna())

        ndt = _read_tsv(
            zf,
            names["NONDERIV_TRANS.TSV"],
            [
                "ACCESSION_NUMBER",
                "TRANS_DATE",
                "TRANS_CODE",
                "TRANS_ACQUIRED_DISP_CD",
                "TRANS_SHARES",
                "TRANS_PRICEPERSHARE",
            ],
        )
        ndt = ndt[ndt["ACCESSION_NUMBER"].isin(keep_acc)].copy()
        ndt["TRANS_CODE"] = ndt["TRANS_CODE"].fillna("").str.strip().str.upper()
        ndt["TRANS_ACQUIRED_DISP_CD"] = ndt["TRANS_ACQUIRED_DISP_CD"].fillna("").str.strip().str.upper()
        ndt = ndt[(ndt["TRANS_CODE"] == "P") & (ndt["TRANS_ACQUIRED_DISP_CD"] == "A")].copy()
        if ndt.empty:
            return []

        own = _read_tsv(
            zf,
            names["REPORTINGOWNER.TSV"],
            [
                "ACCESSION_NUMBER",
                "RPTOWNERNAME",
                "RPTOWNER_RELATIONSHIP",
                "RPTOWNER_TITLE",
            ],
        )
        own = own[own["ACCESSION_NUMBER"].isin(set(ndt["ACCESSION_NUMBER"]))].drop_duplicates(subset=["ACCESSION_NUMBER"], keep="first")

        merged = ndt.merge(sub, on="ACCESSION_NUMBER", how="inner").merge(own, on="ACCESSION_NUMBER", how="left")
        merged["shares"] = pd.to_numeric(merged["TRANS_SHARES"], errors="coerce")
        merged["price"] = pd.to_numeric(merged["TRANS_PRICEPERSHARE"], errors="coerce")
        merged = merged[(merged["shares"] > 0) & (merged["price"] > 0)].copy()

        for _, r in merged.iterrows():
            fdate_raw = str(r.get("FILING_DATE", "")).strip()
            tdate_raw = str(r.get("TRANS_DATE", "")).strip()
            try:
                fdate = pd.to_datetime(fdate_raw).strftime("%Y-%m-%d")
            except Exception:
                continue
            try:
                tdate = pd.to_datetime(tdate_raw).strftime("%Y-%m-%d") if tdate_raw and tdate_raw != "nan" else fdate
            except Exception:
                tdate = fdate
            shares = float(r["shares"])
            price = float(r["price"])
            role = str(r.get("RPTOWNER_TITLE") or "").strip()
            if not role or role == "nan":
                role = str(r.get("RPTOWNER_RELATIONSHIP") or "Other").strip()
            if role == "nan":
                role = "Other"
            ins = str(r.get("RPTOWNERNAME") or "UNKNOWN").strip()
            aff = str(r.get("AFF_10B5_ONE") or "").strip()
            is_10b5 = 1 if aff in ("1", "true", "TRUE", "True") else 0
            cik = str(r.get("ISSUERCIK") or "").strip().lstrip("0")
            acc = str(r.get("ACCESSION_NUMBER") or "").strip()
            url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{acc}-index.htm" if cik and acc else ""
            rows.append(
                {
                    "filing_date": fdate,
                    "txn_date": tdate,
                    "ticker": str(r["ISSUERTRADINGSYMBOL"]),
                    "insider": ins,
                    "role": role[:32],
                    "shares": round(shares, 4),
                    "price": round(price, 4),
                    "dollars": round(shares * price, 2),
                    "is_10b5_1": is_10b5,
                    "filing_url": url,
                }
            )
    return rows


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", default="@midcap,@highbeta,@mega", help="comma-separated/@universe or 'ALL'")
    parser.add_argument("--start-year", type=int, default=2018)
    parser.add_argument("--end-year", type=int, default=2026)
    parser.add_argument("--out", default=str(OUT_CSV))
    args = parser.parse_args()

    target_tickers: set[str] | None = None
    if args.universe.upper() != "ALL":
        target_tickers = set(resolve_symbols(args.universe))
        print(f"Scanning SEC Form 345 quarterly zips {args.start_year}..{args.end_year} for {len(target_tickers)} tickers", flush=True)
    else:
        print(f"Scanning SEC Form 345 quarterly zips {args.start_year}..{args.end_year} for ALL tickers", flush=True)

    all_rows: list[dict[str, Any]] = []
    t0 = time.monotonic()
    qtrs_ok = 0
    for yr in range(args.start_year, args.end_year + 1):
        for q in (1, 2, 3, 4):
            if yr == dt.date.today().year and (q - 1) * 3 + 1 > dt.date.today().month:
                continue
            zpath = _download_zip(yr, q)
            if zpath is None:
                print(f"  {yr}q{q}: unavailable (404/skip)", flush=True)
                continue
            qrows = _parse_quarter_zip(zpath, target_tickers)
            all_rows.extend(qrows)
            qtrs_ok += 1
            print(f"  {yr}q{q}: +{len(qrows)} code-P buys (total {len(all_rows)}, {time.monotonic() - t0:.1f}s)", flush=True)

    # Deduplicate
    seen: set[tuple[str, str, str, str, float, float]] = set()
    uniq: list[dict[str, Any]] = []
    for r in sorted(all_rows, key=lambda x: (x["filing_date"], x["ticker"], x["insider"], x["txn_date"])):
        k = (r["filing_date"], r["txn_date"], r["ticker"], r["insider"], r["shares"], r["price"])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["filing_date", "txn_date", "ticker", "insider", "role", "shares", "price", "dollars", "is_10b5_1", "filing_url"],
        )
        w.writeheader()
        w.writerows(uniq)
    print(f"Done: {qtrs_ok} quarters -> {len(uniq)} unique open-market Form 4 buys -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
