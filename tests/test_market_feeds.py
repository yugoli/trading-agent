"""Offline unit tests for zero-key official market feeds (Cboe, options skew, CFTC, Form 4, FINRA, 13F)."""

from __future__ import annotations

import os
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from trader.market_feeds import (
    FeedError,
    aggregate_form4_clusters,
    analyze_options_positioning,
    analyze_short_volume,
    bs_option_delta,
    cached_get,
    compare_13f_holdings,
    compute_vix_term_structure,
    parse_13f_xml,
    parse_cboe_index_csv,
    parse_cftc_tff_rows,
    parse_edgar_company_index_form4,
    parse_finra_short_volume_text,
    parse_form4_xml,
    render_13f_consensus,
    render_cftc_positioning,
    render_form4_report,
    render_options_positioning,
    render_short_volume,
    render_vix_term,
    summarize_13f_consensus,
    Institutional13FReport,
)


def test_cached_get_cache_hit_ttl_expiry_and_404(tmp_path):
    calls: list[str] = []

    class _FakeSession:
        def __init__(self, responses):
            self.responses = list(responses)

        def get(self, url, params=None, headers=None, timeout=None):
            calls.append(url)
            status, content = self.responses.pop(0)
            return SimpleNamespace(status_code=status, content=content)

    fake = _FakeSession([(200, b"first"), (200, b"second"), (404, b"missing"), (500, b"err"), (500, b"err")])
    with patch("trader.market_feeds._get_session", return_value=fake), patch("trader.market_feeds.time.sleep"):
        r1 = cached_get("https://example.com/a", ttl_hours=6.0, cache_dir=tmp_path)
        r2 = cached_get("https://example.com/a", ttl_hours=6.0, cache_dir=tmp_path)
        assert r1 == "first" and r2 == "first"
        assert len(calls) == 1

        # Expire cache file timestamp -> triggers re-fetch
        cached_files = list(tmp_path.iterdir())
        assert len(cached_files) == 1
        old = time.time() - 8 * 3600
        os.utime(cached_files[0], (old, old))
        r3 = cached_get("https://example.com/a", ttl_hours=6.0, cache_dir=tmp_path)
        assert r3 == "second" and len(calls) == 2

        # 404 propagates FileNotFoundError immediately without retry
        with pytest.raises(FileNotFoundError):
            cached_get("https://example.com/missing", ttl_hours=0.0, retries=3, cache_dir=tmp_path)
        assert len(calls) == 3

        # 500 retries and raises FeedError
        with pytest.raises(FeedError, match="GET failed"):
            cached_get("https://example.com/err", ttl_hours=0.0, retries=2, cache_dir=tmp_path)
        assert len(calls) == 5


def test_cboe_vix_term_structure_contango_backwardation_and_missing():
    csv_vix = "DATE,OPEN,HIGH,LOW,CLOSE\n12/10/2026,15.0,16.0,14.5,15.2\n12/11/2026,15.2,16.5,15.0,16.0\n"
    csv_3m = "DATE,VIX3M\n12/10/2026,18.0\n12/11/2026,19.0\n"
    s_vix = parse_cboe_index_csv(csv_vix, "VIX")
    s_3m = parse_cboe_index_csv(csv_3m, "VIX3M")

    idx = pd.bdate_range("2025-01-02", periods=60)
    full = compute_vix_term_structure({
        "VIX9D": pd.Series(np.full(60, 14.0), index=idx),
        "VIX": pd.Series(np.full(60, 16.0), index=idx),
        "VIX3M": pd.Series(np.full(60, 19.0), index=idx),
        "VIX6M": pd.Series(np.full(60, 20.5), index=idx),
        "VVIX": pd.Series(np.linspace(80.0, 95.0, 60), index=idx),
    })
    assert full.shape == "full_contango" and full.backwardation is False
    assert full.ratio_vix_3m == pytest.approx(16.0 / 19.0, rel=1e-3)
    assert full.pctile_vvix_3y == pytest.approx(100.0)
    assert "full_contango" in render_vix_term(full)

    # Backwardation (VIX > VIX3M) without optional VIX9D/VIX6M
    back = compute_vix_term_structure({
        "VIX": pd.Series([15.0, 24.0], index=s_vix.index),
        "VIX3M": pd.Series([18.0, 21.0], index=s_3m.index),
    })
    assert back.shape == "backwardation" and back.backwardation is True
    assert back.ratio_vix_3m > 1.0
    assert back.vix9d is None and "BACKWARDATION" in render_vix_term(back)

    # Mixed (9D > VIX while VIX < VIX3M)
    mixed = compute_vix_term_structure({
        "VIX9D": pd.Series([17.5], index=s_vix.index[-1:]),
        "VIX": s_vix.iloc[-1:],
        "VIX3M": s_3m.iloc[-1:],
        "VIX6M": pd.Series([21.0], index=s_vix.index[-1:]),
    })
    assert mixed.shape == "mixed" and mixed.backwardation is False

    with pytest.raises(FeedError, match="VIX3M"):
        compute_vix_term_structure({"VIX": s_vix})


def test_options_positioning_delta_skew_and_oi_pins():
    assert 0.45 < bs_option_delta("call", 500.0, 500.0, 30 / 365.0, 0.20) < 0.55
    assert -0.55 < bs_option_delta("put", 500.0, 500.0, 30 / 365.0, 0.20) < -0.45
    assert np.isnan(bs_option_delta("call", 500.0, 500.0, 0.0, 0.20))

    spot = 500.0
    atm_iv = 0.20
    rows = []
    # 3 DTE near expiry for nearest P/C OI
    rows.append({"strike": 495.0, "volume": 100, "openInterest": 2000, "impliedVolatility": 0.22, "bid": 1.0, "ask": 1.2, "kind": "put", "expiry": "2026-12-20", "days": 3})
    rows.append({"strike": 505.0, "volume": 50, "openInterest": 1000, "impliedVolatility": 0.19, "bid": 1.0, "ask": 1.2, "kind": "call", "expiry": "2026-12-20", "days": 3})
    # 30 DTE chain with 1.0 vol pt/1% put skew and 0.5 vol pt/1% call skew
    for k in range(440, 565, 5):
        otm_pct = (k - spot) / spot * 100.0
        iv_put = atm_iv - 1.0 * min(otm_pct, 0.0) / 100.0
        iv_call = max(atm_iv - 0.5 * max(otm_pct, 0.0) / 100.0, atm_iv * 0.6)
        oi_p = 5000 if k == 480 else 200
        oi_c = 4500 if k == 520 else 150
        rows.append({"strike": float(k), "volume": 200, "openInterest": oi_p, "impliedVolatility": iv_put, "bid": 1.5, "ask": 1.7, "kind": "put", "expiry": "2027-01-16", "days": 30})
        rows.append({"strike": float(k), "volume": 300, "openInterest": oi_c, "impliedVolatility": iv_call, "bid": 1.5, "ask": 1.7, "kind": "call", "expiry": "2027-01-16", "days": 30})
    # Far-away strikes outside +/-15% should be ignored in top_oi_strikes
    rows.append({"strike": 350.0, "volume": 10, "openInterest": 99999, "impliedVolatility": 0.40, "bid": 0.1, "ask": 0.2, "kind": "put", "expiry": "2027-01-16", "days": 30})

    pos = analyze_options_positioning("QQQ", spot, pd.DataFrame(rows))
    assert pos.pc_oi_nearest == pytest.approx(2.0)
    assert pos.skew_expiry == "2027-01-16" and pos.skew_days == 30
    assert pos.skew_25d_pts is not None and pos.skew_25d_pts > 3.0
    assert pos.implied_put_skew_per_pct == pytest.approx(1.0, abs=0.1)
    assert pos.implied_call_skew_per_pct == pytest.approx(0.5, abs=0.1)
    top_strikes = [s["strike"] for s in pos.top_oi_strikes]
    assert 350.0 not in top_strikes and top_strikes[:2] == [480.0, 520.0]
    rendered = render_options_positioning([pos])
    assert "25dP" in rendered and "Top OI pins" in rendered


def test_cftc_tff_parsing_and_extremes():
    dates = pd.date_range("2026-06-02", periods=20, freq="W-TUE")
    rows = [
        {
            "report_date_as_yyyy_mm_dd": d.strftime("%Y-%m-%d"),
            "lev_money_positions_long": 100_000 + i * 2000,
            "lev_money_positions_short": 80_000,
            "open_interest_all": 500_000,
        }
        for i, d in enumerate(dates)
    ]
    res = parse_cftc_tff_rows("E-mini S&P 500", rows)
    assert res is not None
    assert res.net == (100_000 + 19 * 2000) - 80_000
    assert res.net_wk_chg == 2000
    assert res.pctile_3y == pytest.approx(100.0)
    assert res.extreme == "LONG_CROWDED"
    assert "LONG_CROWDED" in render_cftc_positioning([res])

    # Short extreme
    rows_short = [
        {
            "report_date_as_yyyy_mm_dd": d.strftime("%Y-%m-%d"),
            "lev_money_positions_long": 50_000,
            "lev_money_positions_short": 60_000 + i * 3000,
            "open_interest_all": 400_000,
        }
        for i, d in enumerate(dates)
    ]
    short_res = parse_cftc_tff_rows("VIX futures", rows_short)
    assert short_res is not None and short_res.extreme == "SHORT_CROWDED"
    assert parse_cftc_tff_rows("Empty", []) is None


def test_form4_index_xml_and_clusters():
    idx_txt = (
        "ACME CORP                                                     4           123456      2026-12-15  edgar/data/123456/0001234567-26-000001.txt\n"
        "ACME CORP                                                     4/A         123456      2026-12-15  edgar/data/123456/0001234567-26-000002.txt\n"
        "BETA INC                                                      10-K        789012      2026-12-15  edgar/data/789012/0007890123-26-000003.txt\n"
        "GAMMA CO                                                      4           555555      2026-12-15  edgar/data/555555/0005555555-26-000004.txt\n"
    )
    paths = parse_edgar_company_index_form4(idx_txt)
    assert paths == [
        "edgar/data/123456/0001234567-26-000001.txt",
        "edgar/data/555555/0005555555-26-000004.txt",
    ]

    xml_p = """<SEC-DOCUMENT><XML>
    <ownershipDocument>
      <issuer><issuerName>Acme Corp</issuerName><issuerTradingSymbol>ACME</issuerTradingSymbol></issuer>
      <reportingOwner>
        <reportingOwnerId><rptOwnerName>Jane Doe</rptOwnerName></reportingOwnerId>
        <reportingOwnerRelationship><officerTitle>CEO</officerTitle></reportingOwnerRelationship>
      </reportingOwner>
      <nonDerivativeTable>
        <nonDerivativeTransaction>
          <transactionDate><value>2026-12-15</value></transactionDate>
          <transactionCoding><transactionCode>P</transactionCode></transactionCoding>
          <transactionAmounts>
            <transactionShares><value>5000</value></transactionShares>
            <transactionPricePerShare><value>20.00</value></transactionPricePerShare>
            <transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode>
          </transactionAmounts>
        </nonDerivativeTransaction>
        <nonDerivativeTransaction>
          <transactionDate><value>2026-12-15</value></transactionDate>
          <transactionCoding><transactionCode>A</transactionCode></transactionCoding>
          <transactionAmounts>
            <transactionShares><value>10000</value></transactionShares>
            <transactionPricePerShare><value>0</value></transactionPricePerShare>
            <transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode>
          </transactionAmounts>
        </nonDerivativeTransaction>
        <nonDerivativeTransaction>
          <transactionDate><value>2026-12-15</value></transactionDate>
          <transactionCoding><transactionCode>S</transactionCode></transactionCoding>
          <transactionAmounts>
            <transactionShares><value>3000</value></transactionShares>
            <transactionPricePerShare><value>22.00</value></transactionPricePerShare>
            <transactionAcquiredDisposedCode><value>D</value></transactionAcquiredDisposedCode>
          </transactionAmounts>
        </nonDerivativeTransaction>
      </nonDerivativeTable>
    </ownershipDocument></XML></SEC-DOCUMENT>"""
    buys1 = parse_form4_xml(xml_p, "https://sec.gov/1")
    assert len(buys1) == 1
    assert buys1[0].ticker == "ACME" and buys1[0].dollars == pytest.approx(100_000.0) and buys1[0].role == "CEO"

    xml_dir = xml_p.replace("Jane Doe", "Bob Smith").replace("<officerTitle>CEO</officerTitle>", "<isDirector>1</isDirector>")
    buys2 = parse_form4_xml(xml_dir, "https://sec.gov/2")
    assert buys2[0].role == "Director"

    # Non-cluster small buy ignored unless in symbol watchlist or >= $250k
    xml_small = xml_p.replace("ACME", "TINY").replace("5000", "2000")  # $40k
    buys3 = parse_form4_xml(xml_small, "https://sec.gov/3")

    clusters = aggregate_form4_clusters(buys1 + buys2 + buys3, min_dollars=25_000.0)
    assert len(clusters) == 1 and clusters[0].ticker == "ACME" and clusters[0].insiders == 2
    assert "ACME" in render_form4_report(buys1 + buys2, clusters)


def test_finra_short_volume_zscores_and_market_top():
    rows = ["Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market"]
    # 10 prior days where TSLA is 40%..44% and AAPL is 50%..54%
    for d in range(1, 11):
        ds = f"202612{d:02d}"
        tsla_sv = 400_000 + (d % 3) * 15_000
        aapl_sv = 500_000 + (d % 3) * 10_000
        rows.append(f"{ds}|TSLA|{tsla_sv}|0|1000000|Q")
        rows.append(f"{ds}|AAPL|{aapl_sv}|0|1000000|Q")
    # Latest day: TSLA surges to 75%, AAPL drops to 20%, GME liquid 80% (>2M), ILLIQ 90% (<2M)
    rows.append("20261215|TSLA|1500000|0|2000000|Q")
    rows.append("20261215|AAPL|200000|0|1000000|Q")
    rows.append("20261215|GME|2400000|0|3000000|Q")
    rows.append("20261215|ILLIQ|900000|0|1000000|Q")

    df = parse_finra_short_volume_text("\n".join(rows))
    wl, top = analyze_short_volume(df, ["TSLA", "AAPL"], top_market_wide=5)
    by_sym = {r.symbol: r for r in wl}
    assert by_sym["TSLA"].short_ratio_pct == pytest.approx(75.0)
    assert by_sym["TSLA"].zscore is not None and by_sym["TSLA"].zscore > 5.0
    assert by_sym["TSLA"].vol_vs_avg == pytest.approx(2.0)
    assert by_sym["AAPL"].zscore is not None and by_sym["AAPL"].zscore < -5.0

    top_syms = [r.symbol for r in top]
    assert "GME" in top_syms and "ILLIQ" not in top_syms
    assert "TSLA" in render_short_volume(wl, top)


def test_sec_13f_xml_namespace_dollar_rule_and_consensus():
    xml_cur = b"""<?xml version="1.0" encoding="UTF-8"?>
    <informationTable xmlns="http://www.sec.gov/edgar/document/thirteenf/informationtable">
      <infoTable>
        <nameOfIssuer>NVIDIA CORP</nameOfIssuer>
        <cusip>67066G104</cusip>
        <value>5000000</value>
        <shrsOrPrnAmt><sshPrnamt>50000</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt>
      </infoTable>
      <infoTable>
        <nameOfIssuer>NVIDIA CORP</nameOfIssuer>
        <cusip>67066G104</cusip>
        <value>5000000</value>
        <shrsOrPrnAmt><sshPrnamt>50000</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt>
      </infoTable>
      <infoTable>
        <nameOfIssuer>APPLE CALL</nameOfIssuer>
        <cusip>037833100</cusip>
        <value>9000000</value>
        <putCall>Call</putCall>
        <shrsOrPrnAmt><sshPrnamt>10000</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt>
      </infoTable>
      <infoTable>
        <nameOfIssuer>BOND NOTE</nameOfIssuer>
        <cusip>912828XX0</cusip>
        <value>1000000</value>
        <shrsOrPrnAmt><sshPrnamt>1000</sshPrnamt><sshPrnamtType>PRN</sshPrnamtType></shrsOrPrnAmt>
      </infoTable>
    </informationTable>"""

    # Pre-2023 rule multiplies value by 1000
    xml_prev = b"""<informationTable>
      <infoTable>
        <nameOfIssuer>NVIDIA CORP</nameOfIssuer>
        <cusip>67066G104</cusip>
        <value>2000</value>
        <shrsOrPrnAmt><sshPrnamt>20000</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt>
      </infoTable>
      <infoTable>
        <nameOfIssuer>OLD CORP</nameOfIssuer>
        <cusip>111111111</cusip>
        <value>3000</value>
        <shrsOrPrnAmt><sshPrnamt>30000</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt>
      </infoTable>
    </informationTable>"""

    cur = parse_13f_xml(xml_cur, filed_date="2026-11-14")
    prev = parse_13f_xml(xml_prev, filed_date="2022-11-14")
    assert len(cur) == 1 and cur.iloc[0]["value"] == pytest.approx(10_000_000.0)
    assert cur.iloc[0]["shares"] == pytest.approx(100_000.0)
    assert prev.loc[prev["cusip"] == "67066G104", "value"].iloc[0] == pytest.approx(2_000_000.0)

    comp = compare_13f_holdings(cur, prev)
    nvda = comp[comp["cusip"] == "67066G104"].iloc[0]
    old = comp[comp["cusip"] == "111111111"].iloc[0]
    assert nvda["kind"] == "hold" and nvda["trade"] == pytest.approx(8_000_000.0)
    assert old["kind"] == "EXIT" and old["trade"] == pytest.approx(-3_000_000.0)

    added, cut = summarize_13f_consensus([
        ("Citadel Advisors", "2026-09-30", comp),
        ("Millennium", "2026-09-30", comp),
    ])
    assert added[0]["cusip"] == "67066G104" and added[0]["funds"] == 2
    assert cut[0]["cusip"] == "111111111" and cut[0]["funds"] == 2

    rep = Institutional13FReport(
        funds_compared=(("Citadel Advisors", "2026-09-30"), ("Millennium", "2026-09-30")),
        most_added=tuple(added),
        most_cut=tuple(cut),
        warnings=(),
    )
    txt = render_13f_consensus(rep)
    assert "NVIDIA CORP" in txt and "OLD CORP" in txt
