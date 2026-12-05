"""Historical loader requests split- and dividend-adjusted bars."""

import pandas as pd
import pytest

from trader import data


class _Client:
    seen = []

    def __init__(self, *args, **kwargs):
        pass

    def get_stock_bars(self, request):
        _Client.seen.append(request)
        idx = pd.MultiIndex.from_tuples(
            [("TQQQ", pd.Timestamp("2026-01-05 15:00", tz="UTC"))], names=["symbol", "timestamp"]
        )
        frame = pd.DataFrame({"open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0], "volume": [1.0]}, index=idx)
        return type("Bars", (), {"df": frame})()


def test_alpaca_loader_requests_adjusted_prices(monkeypatch):
    from alpaca.data.enums import Adjustment

    monkeypatch.setenv("ALPACA_API_KEY", "test")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "test")
    monkeypatch.setattr("alpaca.data.historical.StockHistoricalDataClient", _Client)
    bars = data.load_bars("TQQQ", "1h", 5, "alpaca")
    assert _Client.seen[-1].adjustment == Adjustment.ALL
    assert list(bars.columns) == ["Open", "High", "Low", "Close", "Volume"]


def test_alpaca_loader_supports_daily_bars(monkeypatch):
    from alpaca.data.timeframe import TimeFrameUnit

    class _DailyClient:
        seen = []

        def __init__(self, *args, **kwargs):
            pass

        def get_stock_bars(self, request):
            _DailyClient.seen.append(request)
            idx = pd.MultiIndex.from_tuples(
                [
                    ("SPY", pd.Timestamp("2026-01-05 05:00", tz="UTC")),  # 00:00 ET midnight
                    ("SPY", pd.Timestamp("2026-01-06 05:00", tz="UTC")),
                ],
                names=["symbol", "timestamp"],
            )
            frame = pd.DataFrame(
                {"open": [100.0, 101.0], "high": [102.0, 103.0], "low": [99.0, 100.0], "close": [101.0, 102.0], "volume": [10.0, 12.0]},
                index=idx,
            )
            return type("Bars", (), {"df": frame})()

    monkeypatch.setenv("ALPACA_API_KEY", "test")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "test")
    monkeypatch.setattr("alpaca.data.historical.StockHistoricalDataClient", _DailyClient)
    bars = data.load_bars("SPY", "1d", 10, "alpaca")
    assert _DailyClient.seen[-1].timeframe.unit == TimeFrameUnit.Day
    assert len(bars) == 2


def test_load_bars_rejects_bad_inputs():
    with pytest.raises(data.BarsError):
        data.load_bars("TQQQ", "2m", 5)
    with pytest.raises(data.BarsError):
        data.load_bars("TQQQ", "5m", 0)
