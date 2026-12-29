"""Tests for paper fill slippage tracking, reconciliation, and reporting."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import pytest

from trader.journal import Journal
from trader.risk import Decision, OrderIntent
from trader.slippage import reconcile_fills, render_slippage_report, slippage_bps, summarize


def test_slippage_bps_sign_convention():
    # Buy paying more than reference = positive (adverse) slippage
    assert slippage_bps("buy", 100.0, 100.20) == pytest.approx(20.0)
    # Buy paying less = negative (price improvement)
    assert slippage_bps("buy", 100.0, 99.90) == pytest.approx(-10.0)
    # Sell receiving less than reference = positive (adverse) slippage
    assert slippage_bps("sell", 100.0, 99.80) == pytest.approx(20.0)
    # Sell receiving more = negative (price improvement)
    assert slippage_bps("sell", 100.0, 100.15) == pytest.approx(-15.0)


def test_slippage_bps_rejects_bad_inputs():
    with pytest.raises(ValueError, match="side"):
        slippage_bps("short", 100.0, 100.0)
    with pytest.raises(ValueError, match="positive"):
        slippage_bps("buy", 0.0, 100.0)


def test_summarize_flags_excess_slippage():
    s = summarize([15.0, 25.0, 20.0], assumed_bps=5.0)
    assert s is not None
    assert s.count == 3
    assert s.mean_bps == pytest.approx(20.0)
    assert s.median_bps == pytest.approx(20.0)
    assert s.exceeds_assumed is True

    ok = summarize([1.0, 3.0, 2.0], assumed_bps=5.0)
    assert ok is not None and ok.exceeds_assumed is False
    assert summarize([]) is None


@dataclass
class _FakeOrder:
    filled_avg_price: str | None
    filled_qty: str | None
    filled_at: pd.Timestamp | None


class _FakeClient:
    def __init__(self, orders: dict[str, _FakeOrder]) -> None:
        self._orders = orders

    def get_order_by_id(self, order_id: str) -> _FakeOrder:
        return self._orders[order_id]


def test_journal_reconciles_new_and_legacy_orders(tmp_path):
    j = Journal(tmp_path / "journal.db")
    # 1) New-style order with recorded reference price
    j.record_order_ref("ord-new", "TSLA", "orb", "buy", "2026-12-07T14:45:00+00:00", 250.0)
    # 2) Legacy event row with no `fills` entry yet
    j.record(
        "QQQ",
        "monday_intraday",
        1.0,
        OrderIntent("QQQ", "buy", 500.0, 1.0),
        Decision(True, "ok"),
        "ord-legacy",
    )

    pending_ids = {row["order_id"] for row in j.unreconciled_orders()}
    assert pending_ids == {"ord-new", "ord-legacy"}

    client = _FakeClient(
        {
            "ord-new": _FakeOrder("250.50", "2", pd.Timestamp("2026-12-07T14:45:12+00:00")),
            "ord-legacy": _FakeOrder("500.25", "1", pd.Timestamp("2026-12-07T14:35:05+00:00")),
        }
    )

    def _bar_loader(sym: str, ts: pd.Timestamp) -> pd.DataFrame:
        idx = pd.DatetimeIndex([ts.floor("1min")])
        open_px = 250.10 if sym == "TSLA" else 500.00
        return pd.DataFrame({"Open": [open_px], "High": [open_px], "Low": [open_px], "Close": [open_px], "Volume": [100]}, index=idx)

    count = reconcile_fills(j, client, bar_loader=_bar_loader)
    assert count == 2
    assert j.unreconciled_orders() == []

    recs = j.slippage_records()
    assert len(recs) == 2
    tsla = next(r for r in recs if r.symbol == "TSLA")
    assert tsla.slip_vs_signal_bps == pytest.approx(20.0, abs=0.1)
    assert tsla.slip_vs_open_bps == pytest.approx(15.99, abs=0.1)

    report = render_slippage_report(recs, assumed_bps=5.0)
    assert "TSLA" in report and "QQQ" in report
    assert "EXCEEDS ASSUMED" in report


def test_unfilled_limit_order_adverse_selection_and_migration(tmp_path):
    from trader.slippage import missed_move_bps, summarize_fill_rate

    assert missed_move_bps("buy", 100.0, 101.0) == pytest.approx(100.0)   # ran up without us = +100bp adverse
    assert missed_move_bps("sell", 100.0, 99.0) == pytest.approx(100.0)   # dropped without us = +100bp adverse

    j = Journal(tmp_path / "journal.db")
    j.record_order_ref(
        "ord-fill", "CSQ", "cef_discount", "buy",
        "2026-12-08T15:54:00+00:00", 15.00, order_type="limit", limit_price=15.02,
    )
    j.record_order_ref(
        "ord-miss", "ETV", "cef_discount", "buy",
        "2026-12-08T15:54:00+00:00", 14.00, order_type="limit", limit_price=14.02,
    )

    @dataclass
    class _LimOrder:
        filled_avg_price: str | None
        filled_qty: str | None
        filled_at: pd.Timestamp | None
        status: str
        order_type: str = "limit"
        limit_price: str | None = None

    client = _FakeClient(
        {
            "ord-fill": _LimOrder("15.01", "10", pd.Timestamp("2026-12-08T15:54:05+00:00"), "filled", "limit", "15.02"),
            "ord-miss": _LimOrder(None, "0", None, "expired", "limit", "14.02"),
        }
    )

    def _bars(sym: str, ts: pd.Timestamp) -> pd.DataFrame:
        t0 = ts.floor("1min")
        # ETV ran up to 14.30 by end of session after limit 14.02 went unfilled -> ~+200bp missed move
        pxs = [15.00, 15.05] if sym == "CSQ" else [14.00, 14.30]
        return pd.DataFrame(
            {"Open": pxs, "High": pxs, "Low": pxs, "Close": pxs, "Volume": [100, 100]},
            index=pd.DatetimeIndex([t0, t0 + pd.Timedelta(minutes=5)]),
        )

    assert reconcile_fills(j, client, bar_loader=_bars) == 2
    # Terminal expired order must NOT stay in unreconciled_orders()
    assert j.unreconciled_orders() == []

    recs = j.slippage_records()
    fr = summarize_fill_rate(recs)
    assert fr is not None
    assert fr.filled == 1 and fr.unfilled_terminal == 1
    assert fr.fill_rate_pct == pytest.approx(50.0)
    assert fr.adverse_selection_flag is True
    assert fr.mean_missed_bps is not None and fr.mean_missed_bps > 150.0

    rep = render_slippage_report(recs, assumed_bps=5.0)
    assert "Fill rate & unfilled orders:" in rep
    assert "ADVERSE SELECTION" in rep
    assert "expired" in rep
