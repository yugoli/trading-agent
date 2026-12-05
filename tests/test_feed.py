"""Tests for live-feed gap detection, backfill and hardened REST sessions."""

from unittest.mock import patch

import pandas as pd
import pytest
import requests
from requests.adapters import HTTPAdapter

from trader.bars import COLUMNS
from trader.feed import GapFill, ingest, merge_minutes, missing_minutes
from trader.journal import Journal
from trader.net import REST_TIMEOUT_S, harden
from trader.risk import RiskLimits
from trader.status import AccountStatus, DeploymentStatus, render_report

TZ = "America/New_York"


def ts(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz=TZ)


def minutes(start: str, count: int, price: float = 100.0) -> pd.DataFrame:
    index = pd.date_range(ts(start), periods=count, freq="1min")
    return pd.DataFrame([[price, price + 1, price - 1, price, 10.0]] * count, columns=list(COLUMNS), index=index)


# --- missing_minutes --------------------------------------------------------


def test_missing_minutes_contiguous_is_zero():
    assert missing_minutes(ts("2026-11-27 10:00"), ts("2026-11-27 10:01")) == 0


def test_missing_minutes_counts_the_hole():
    assert missing_minutes(ts("2026-11-27 10:00"), ts("2026-11-27 10:05")) == 4


def test_missing_minutes_new_day_counts_from_session_open():
    assert missing_minutes(ts("2026-11-26 15:59"), ts("2026-11-27 09:30")) == 0
    assert missing_minutes(ts("2026-11-26 15:59"), ts("2026-11-27 09:35")) == 5


def test_missing_minutes_without_history_counts_from_session_open():
    assert missing_minutes(None, ts("2026-11-27 09:32")) == 2


def test_missing_minutes_never_negative():
    assert missing_minutes(ts("2026-11-27 10:05"), ts("2026-11-27 10:01")) == 0


# --- merge_minutes ----------------------------------------------------------


def test_merge_minutes_unions_sorted_and_keeps_existing_on_overlap():
    existing = minutes("2026-11-27 10:00", 2, price=100.0)
    fresh = minutes("2026-11-27 09:59", 4, price=200.0)
    merged = merge_minutes(existing, fresh)
    assert list(merged.index) == list(pd.date_range(ts("2026-11-27 09:59"), periods=4, freq="1min"))
    assert merged.loc[ts("2026-11-27 10:00"), "Close"] == 100.0
    assert merged.loc[ts("2026-11-27 09:59"), "Close"] == 200.0


def test_merge_minutes_does_not_mutate_inputs():
    existing = minutes("2026-11-27 10:00", 2)
    fresh = minutes("2026-11-27 10:02", 1)
    before = existing.copy()
    merge_minutes(existing, fresh)
    pd.testing.assert_frame_equal(existing, before)


# --- ingest -----------------------------------------------------------------


def test_ingest_contiguous_bar_skips_fetch():
    history = minutes("2026-11-27 10:00", 3)
    row = minutes("2026-11-27 10:03", 1)

    def fetch():
        raise AssertionError("must not fetch when the feed is contiguous")

    out, gap = ingest("TSLA", history, row, fetch)
    assert gap is None
    assert out.index[-1] == ts("2026-11-27 10:03") and len(out) == 4


def test_ingest_backfills_a_hole():
    history = minutes("2026-11-27 10:00", 2)  # 10:00, 10:01
    row = minutes("2026-11-27 10:06", 1)  # 10:02-10:05 lost in a reconnect
    out, gap = ingest("TSLA", history, row, lambda: minutes("2026-11-27 09:30", 37))
    assert gap == GapFill("TSLA", missing=4, filled=4)
    assert list(out.index[-7:]) == list(pd.date_range(ts("2026-11-27 10:00"), periods=7, freq="1min"))


def test_ingest_ignores_backfill_bars_after_the_new_bar():
    history = minutes("2026-11-27 10:00", 1)
    row = minutes("2026-11-27 10:03", 1)
    out, gap = ingest("TSLA", history, row, lambda: minutes("2026-11-27 10:00", 10))
    assert out.index[-1] == ts("2026-11-27 10:03")
    assert gap.filled == 2


def test_ingest_partial_backfill_reports_unfilled():
    history = minutes("2026-11-27 10:00", 1)
    row = minutes("2026-11-27 10:05", 1)
    out, gap = ingest("TSLA", history, row, lambda: minutes("2026-11-27 10:01", 2))
    assert gap == GapFill("TSLA", missing=4, filled=2)
    assert gap.unfilled == 2
    assert len(out) == 4


def test_ingest_fetch_failure_keeps_the_new_bar():
    history = minutes("2026-11-27 10:00", 1)
    row = minutes("2026-11-27 10:05", 1)

    def fetch():
        raise requests.ConnectionError("down")

    out, gap = ingest("TSLA", history, row, fetch)
    assert gap == GapFill("TSLA", missing=4, filled=0)
    assert out.index[-1] == ts("2026-11-27 10:05")


# --- journal ----------------------------------------------------------------


def test_journal_gap_counts_today(tmp_path):
    journal = Journal(tmp_path / "j.db")
    journal.record_gap(GapFill("TSLA", missing=4, filled=4))
    journal.record_gap(GapFill("TSLA", missing=3, filled=1))
    journal.record_gap(GapFill("QQQ", missing=1, filled=0))
    assert journal.gaps_today("TSLA") == (2, 2)
    assert journal.gaps_today("QQQ") == (1, 1)
    assert journal.gaps_today("SPY") == (0, 0)


def test_journal_usable_from_another_thread(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    journal = Journal(tmp_path / "j.db")
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(journal.record_equity, 100.0).result()
    assert journal.drawdown_usd(90.0) == pytest.approx(10.0)


# --- report -----------------------------------------------------------------


def test_render_report_shows_feed_gaps():
    limits = RiskLimits(1000, 50, 10, 120, max_drawdown_usd=100)
    account = AccountStatus(equity_usd=100_000.0, day_pnl_usd=0.0, drawdown_usd=0.0, kill_switch=False)
    rows = (
        DeploymentStatus("orb", "TSLA", 0.47, 0.0, 0.0, 0, 0, 0, evaluations=40, gaps=3, unfilled_minutes=2),
    )
    text = render_report("eod", "2026-11-27 16:10 ET", account, limits, rows)
    assert "Feed gaps" in text
    assert "| 3 (2 unfilled) |" in text
    assert "Data gaps not backfilled" in text and "TSLA" in text


# --- net --------------------------------------------------------------------


class _Client:
    def __init__(self) -> None:
        self._session = requests.Session()


def test_harden_mounts_retrying_adapter_for_reads_only():
    client = harden(_Client())
    adapter = client._session.get_adapter("https://paper-api.alpaca.markets/v2/account")
    retry = adapter.max_retries
    assert retry.read >= 1 and retry.connect >= 1
    assert "GET" in retry.allowed_methods
    assert "POST" not in retry.allowed_methods  # never resend an order


def test_harden_applies_default_timeout():
    client = harden(_Client())
    adapter = client._session.get_adapter("https://paper-api.alpaca.markets/v2/account")
    seen = {}

    def fake_send(self, request, **kwargs):
        seen.update(kwargs)
        raise requests.ConnectionError("stop here")

    with patch.object(HTTPAdapter, "send", fake_send):
        with pytest.raises(requests.ConnectionError):
            adapter.send(requests.Request("GET", "https://x").prepare())
    assert seen["timeout"] == REST_TIMEOUT_S


def test_harden_warns_and_passes_through_client_without_session(caplog):
    client = object()
    assert harden(client) is client
    assert "without timeout or retry" in caplog.text


def test_gap_fill_likely_iex_empty():
    assert GapFill("QQQ", missing=1, filled=0).likely_iex_empty is True
    assert GapFill("QQQ", missing=1, filled=0, fetch_failed=True).likely_iex_empty is False
    assert GapFill("QQQ", missing=2, filled=0).likely_iex_empty is False
    assert GapFill("QQQ", missing=1, filled=1).likely_iex_empty is False


def test_seconds_until_session_and_close():
    from trader.live import seconds_until_session, seconds_until_session_close

    # Inside active window (09:25-16:05 ET on a regular weekday)
    assert seconds_until_session(ts("2026-12-03 10:00")) == 0.0
    assert seconds_until_session(ts("2026-12-03 09:25")) == 0.0
    # Pre-market: 15 min before 09:25 ET
    assert seconds_until_session(ts("2026-12-03 09:10")) == pytest.approx(900.0)
    # Friday after 16:05 ET sleeps until Monday 09:25 ET
    fri_after = ts("2026-12-04 16:10")
    mon_open = ts("2026-12-07 09:25")
    assert seconds_until_session(fri_after) == pytest.approx((mon_open - fri_after).total_seconds())
    # Close countdown at 16:00 ET is 5 minutes (300s)
    assert seconds_until_session_close(ts("2026-12-03 16:00")) == pytest.approx(300.0)
    assert seconds_until_session_close(ts("2026-12-03 16:10")) == 0.0


def test_completed_bars_daily_completes_at_1554():
    from trader.bars import completed_bars

    # Before 15:54 ET, today's daily bar is still partial and dropped
    partial = pd.concat([minutes("2026-12-02 09:30", 390), minutes("2026-12-03 09:30", 384)])  # ends 15:53
    assert len(completed_bars(partial, "1d")) == 1
    # Once 15:54 arrives, today's daily bar is complete so live orders fill before 16:00 close
    complete = pd.concat([minutes("2026-12-02 09:30", 390), minutes("2026-12-03 09:30", 385)])  # ends 15:54
    assert len(completed_bars(complete, "1d")) == 2
