"""Drive the paper runner end to end with a fake broker and stream, in both gauge modes."""

import asyncio
import types

import numpy as np
import pandas as pd
import pytest

from trader import strategies  # noqa: F401
from trader import live
from trader.deploy import Deployment
from trader.journal import Journal
from trader.microstructure import load_micro_rules
from trader.risk import RiskLimits

TZ = "America/New_York"
DAY = pd.Timestamp("2026-03-31", tz=TZ)


def session(day, rng, breakout=False):
    idx = pd.date_range(day + pd.Timedelta("9h30min"), day + pd.Timedelta("15h59min"), freq="1min")
    close = 400 + np.cumsum(rng.normal(0, 0.05, len(idx)))
    if breakout:  # flat opening range, then a 5m close above it at 10:05
        close = 400 + 0.05 * np.sin(np.arange(len(idx)))
        close[35:] += 0.6
    return pd.DataFrame({"Open": np.r_[close[0], close[:-1]], "High": close + 0.05, "Low": close - 0.05,
                         "Close": close, "Volume": rng.integers(900, 1100, len(idx)).astype(float)}, index=idx)


class Broker:
    _base_url = "https://paper-api.alpaca.markets"

    def __init__(self, fills):
        self.orders, self.cancelled, self.closed, self.qty, self.fills = [], [], [], 0.0, fills

    def get_account(self):
        return types.SimpleNamespace(equity="10000", last_equity="10000", account_number="PA1")

    def get_open_position(self, symbol):
        from alpaca.common.exceptions import APIError
        if not self.qty:
            raise APIError("{}")
        return types.SimpleNamespace(market_value=str(self.qty * 400), qty=str(self.qty), current_price="400")

    def submit_order(self, order_data):
        self.orders.append(order_data)
        if self.fills:
            self.qty = order_data.qty or order_data.notional / 400
        return types.SimpleNamespace(id=f"o{len(self.orders)}")

    def close_position(self, symbol):
        self.closed.append(symbol)
        self.qty = 0.0
        return types.SimpleNamespace(id="exit")

    def cancel_order_by_id(self, order_id):
        self.cancelled.append(order_id)


def run(monkeypatch, tmp_path, mode, spread, fills=True, deploy_mode="paper", held=0.0):
    rng = np.random.default_rng(4)
    past = pd.concat([session(d, rng) for d in pd.bdate_range(DAY - pd.Timedelta("32D"), DAY - pd.Timedelta("1D"))])
    today = session(DAY, rng, breakout=True)
    broker, clock = Broker(fills), {"now": DAY + pd.Timedelta("9h29min")}

    broker.qty = held

    class Stamp:
        def __call__(self, *a, **k):
            return pd.Timestamp(*a, **k)

        def now(self, tz=None):
            return clock["now"]

    class Done(BaseException):
        pass

    class Stream:
        def __init__(self, *a, **k):
            pass

        def subscribe_bars(self, handler, *symbols):
            self.handler = handler

        def stop(self):
            pass

        def run(self):
            async def feed():
                for ts, r in today.iterrows():
                    clock["now"] = ts + pd.Timedelta("61s")
                    await self.handler(types.SimpleNamespace(
                        symbol="TSLA", timestamp=ts, open=r.Open, high=r.High, low=r.Low, close=r.Close, volume=r.Volume))
            asyncio.run(feed())
            raise Done

    monkeypatch.chdir(tmp_path)
    shim = types.SimpleNamespace(**{k: getattr(pd, k) for k in ("DataFrame", "concat", "Timedelta", "Series")}, Timestamp=Stamp())
    rules = {**load_micro_rules(live.Path(__file__).parents[1] / "config/microstructure.json"), "mode": mode}
    monkeypatch.setattr(live, "pd", shim)
    monkeypatch.setattr(live, "load_micro_rules", lambda: rules)
    monkeypatch.setattr(live, "load_catalysts", lambda *_: ())
    monkeypatch.setattr(live, "_require_keys", lambda: ("k", "s"))
    monkeypatch.setattr(live, "_resolve_startup_limits", lambda: (RiskLimits(1000, 50, 10, 120, 100), None))
    monkeypatch.setattr(live, "check_account_config", lambda _: "paper")
    monkeypatch.setattr(live, "check_broker_login", lambda *a, **k: None)
    monkeypatch.setattr(live, "_paper_client", lambda: broker)
    monkeypatch.setattr(live, "load_bars", lambda *a, **k: past)
    monkeypatch.setattr(live, "current_exposure_multiplier", lambda: (1.0, None))
    half = spread / 2 / 10_000
    monkeypatch.setattr(live, "_latest_nbbo_quote", lambda *_: live.compute_quote_snapshot(400.6 * (1 - half), 400.6 * (1 + half)))
    monkeypatch.setattr("alpaca.data.live.StockDataStream", Stream)
    with pytest.raises(Done):
        live.run_paper((Deployment("orb", "TSLA", 0.09, mode=deploy_mode),))
    rows = Journal()._db.execute("SELECT mode, wants_entry, action, flags FROM gauges").fetchall()
    return broker, rows


def test_observe_mode_keeps_the_market_order_and_logs_every_bar(monkeypatch, tmp_path):
    broker, rows = run(monkeypatch, tmp_path, "observe", spread=40)  # 78 bars + yesterday's last bar at startup
    assert len(broker.orders) == 1 and broker.orders[0].type.value == "market" and broker.orders[0].notional == 90.0
    assert broker.closed == ["TSLA"]
    assert len(rows) == 79 and any(r[1] and r[2] == "skip" and "spread_cap" in r[3] for r in rows)
    assert Journal().slippage_records()[0].arrival_mid == pytest.approx(400.6)


def test_enforce_mode_blocks_a_wide_spread_for_the_whole_signal(monkeypatch, tmp_path):
    broker, _ = run(monkeypatch, tmp_path, "enforce", spread=40)
    assert broker.orders == [] and broker.closed == []
    reasons = [r[0] for r in Journal()._db.execute("SELECT reason FROM events WHERE reason IS NOT NULL")]
    assert len(reasons) == 1 and "spread_cap" in reasons[0]


def test_enforce_mode_enters_with_one_limit_off_mid_and_still_exits(monkeypatch, tmp_path):
    monkeypatch.setattr("trader.live.compute_gauges", lambda *a, **k: calm())
    broker, _ = run(monkeypatch, tmp_path, "enforce", spread=4)
    assert [o.type.value for o in broker.orders] == ["limit"] and broker.orders[0].limit_price == 401.0
    assert 0 < broker.orders[0].qty * 401.0 <= 45.0  # half size from the haircut
    assert broker.closed == ["TSLA"]


def test_enforce_mode_cancels_an_unfilled_entry_and_does_not_chase(monkeypatch, tmp_path):
    monkeypatch.setattr("trader.live.compute_gauges", lambda *a, **k: calm())
    broker, _ = run(monkeypatch, tmp_path, "enforce", spread=4, fills=False)
    assert len(broker.orders) == 1 and broker.cancelled == ["o1"] and broker.closed == []


def calm():
    from trader.microstructure import Gauges
    return Gauges(4.0, 1.0, 1.0, 0.0, 400.0, ("high_rv",), 1.0, 0.5, "reduce")


def test_shadow_sleeve_logs_one_signal_and_sends_nothing(monkeypatch, tmp_path):
    broker, rows = run(monkeypatch, tmp_path, "observe", spread=4, deploy_mode="shadow")
    assert broker.orders == [] and broker.closed == [] and any(r[1] for r in rows)
    reasons = [r[0] for r in Journal()._db.execute("SELECT reason FROM events WHERE reason IS NOT NULL")]
    assert reasons == ["shadow: signal only"]


def test_shadow_sleeve_still_exits_a_held_position(monkeypatch, tmp_path):
    broker, _ = run(monkeypatch, tmp_path, "observe", spread=4, deploy_mode="shadow", held=0.2)
    assert broker.orders == [] and broker.closed == ["TSLA"]
