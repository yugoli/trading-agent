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


def test_load_bars_rejects_bad_inputs():
    with pytest.raises(data.BarsError):
        data.load_bars("TQQQ", "2m", 5)
    with pytest.raises(data.BarsError):
        data.load_bars("TQQQ", "5m", 0)
