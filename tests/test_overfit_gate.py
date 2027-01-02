import json

import numpy as np
import pandas as pd
import pytest

from trader import strategies  # noqa: F401
from trader import overfit_gate as og
from trader.backtest import run_backtest
from trader.overfit_variants import FAMILIES, label
from trader.strategy import REGISTRY


def daily_bars(symbol="PDI", n=2600, drift=0.0, seed=3, month_end_edge=0.0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2014-01-02", periods=n, tz="America/New_York")
    ret = rng.normal(drift, 0.006, n)
    if month_end_edge:
        from trader.strategies.bond_month_end import _trading_days_left_in_month as left
        ret += month_end_edge * np.array([left(d) <= 3 for d in idx.date])
    close = 20 * np.exp(np.cumsum(ret))
    open_ = np.r_[20.0, close[:-1]]
    bars = pd.DataFrame({"Open": open_, "High": np.maximum(open_, close) * 1.002, "Low": np.minimum(open_, close) * 0.998,
                         "Close": close, "Volume": 1e5}, index=idx)
    bars.attrs["symbol"] = symbol
    return bars


def intraday_bars(days=40, seed=5):
    rng = np.random.default_rng(seed)
    idx = pd.DatetimeIndex([t for d in pd.bdate_range("2026-03-02", periods=days, tz="America/New_York")
                            for t in pd.date_range(d + pd.Timedelta("9h30min"), periods=78, freq="5min")])
    close = 200 * np.exp(np.cumsum(rng.normal(0, 0.002, len(idx))))
    open_ = np.r_[200.0, close[:-1]]
    bars = pd.DataFrame({"Open": open_, "High": np.maximum(open_, close) * 1.001, "Low": np.minimum(open_, close) * 0.999,
                         "Close": close, "Volume": 1e5}, index=idx)
    bars.attrs["symbol"] = "TSLA"
    return bars


@pytest.mark.parametrize("name", ["orb", "bond_month_end", "turn_of_month", "macro_ibs_daily"])
def test_chosen_variant_equals_registered_strategy(name):
    family = FAMILIES[name]
    bars = intraday_bars() if family.timeframe == "5m" else daily_bars()
    expected = REGISTRY[name].fn(bars.copy())
    assert expected.sum() > 0
    pd.testing.assert_series_equal(family.targets(bars, **family.chosen), expected, check_names=False)
    assert family.chosen in family.variants()


def test_orb_floor_delays_the_first_entry_fill_to_ten():
    bars = intraday_bars()
    target = FAMILIES["orb"].targets(bars, floor_min=30)
    first = bars.index[(target > 0) & (target.shift(1, fill_value=0) == 0)]
    assert len(first) and min(t.time() for t in first + pd.Timedelta("5min")) >= pd.Timestamp("10:00").time()


def test_variant_returns_match_the_backtester():
    bars = daily_bars()
    target = FAMILIES["bond_month_end"].targets(bars)
    fast = og.variant_daily_returns(bars, target, 10.0)
    slow = run_backtest(REGISTRY["bond_month_end"], bars, cost_bps=10.0, target=target)
    assert og.sharpe_ann(fast) == pytest.approx(og.sharpe_ann(slow.daily_returns), abs=0.05)


def test_holdout_lock_never_moves(tmp_path):
    path = tmp_path / "locks.json"
    idx = daily_bars().index
    first = og.lock_holdout("x", idx, 0.3, path)
    assert og.lock_holdout("x", idx[:500], 0.3, path) == first
    assert (idx < pd.Timestamp(first, tz=idx.tz)).mean() == pytest.approx(0.7, abs=0.01)


def test_event_blocks_hold_equal_trades_and_refuse_thin_samples():
    days = pd.bdate_range("2020-01-01", periods=1600)
    events = days[::20]
    blocks = og.event_blocks(days, events, 16, 2)
    assert set(np.bincount(blocks[::20])) == {5}
    assert og.event_blocks(days, events[:20], 16, 2) is None


def test_pbo_and_reality_check_separate_noise_from_edge():
    rng = np.random.default_rng(0)
    noise = pd.DataFrame(rng.normal(0, 0.01, (1600, 10)), columns=[f"v{i}" for i in range(10)])
    blocks = np.arange(1600) // 100
    best = str((noise.mean() / noise.std()).idxmax())
    assert og.reality_check(noise, best, draws=200, block_min=5, block_max=10) < 0.95
    edge = noise.copy()
    edge["v0"] += 0.0015
    assert og.block_pbo(edge, blocks, 16)[0] < 0.05
    assert og.reality_check(edge, "v0", draws=200, block_min=5, block_max=10) >= 0.95
    assert og.reality_check(edge, "v1", draws=200, block_min=5, block_max=10) < 0.95  # tests the chosen one, not the best


def test_gate_rejects_noise_and_spends_no_holdout(tmp_path):
    report = og.run_gate("bond_month_end", "PDI", lambda s, tf: daily_bars(s, seed=sum(map(ord, s))), registry=tmp_path)
    assert report.verdict == "REJECT"
    assert og.read_jsonl(tmp_path / "holdout_burns.jsonl") == []
    assert len(og.read_jsonl(tmp_path / "overfit_gate.jsonl")) == 1


def test_holdout_is_opened_once_and_refused_after_retuning(tmp_path):
    def load(symbol, tf):
        return daily_bars(symbol, seed=sum(map(ord, symbol)), month_end_edge=0.004)

    burns = tmp_path / "holdout_burns.jsonl"
    first = og.run_gate("bond_month_end", "PDI", load, registry=tmp_path, open_holdout="always")
    again = og.run_gate("bond_month_end", "PDI", load, registry=tmp_path, open_holdout="always")
    assert first.record["holdout"] == again.record["holdout"] and len(og.read_jsonl(burns)) == 1
    tuned = og.run_gate("bond_month_end", "PDI", load, registry=tmp_path, open_holdout="always", chosen={"window": 4})
    assert tuned.verdict == "REJECT" and "new holdout" in tuned.rows[-1].detail
    assert len(og.read_jsonl(burns)) == 1


def test_verdict_rules():
    row = lambda s: og.Row("r", s, "")  # noqa: E731
    assert og.verdict_of([row("pass"), row("info")]) == "PAPER"
    assert og.verdict_of([row("pass"), row("marginal")]) == "SHADOW"
    assert og.verdict_of([row("marginal"), row("reject")]) == "REJECT"


def test_cost_rerun_rule():
    assert og.required_cost_bps([7.0] * 5, 5.0, 1.5, 5) == 5.0
    assert og.required_cost_bps([8.0] * 5, 5.0, 1.5, 5) == 8.0
    assert og.required_cost_bps([80.0] * 4, 5.0, 1.5, 5) == 5.0


def test_eligibility_needs_a_current_paper_record_at_live_cost(tmp_path):
    ledger = tmp_path / "gate.jsonl"
    family = FAMILIES["bond_month_end"]
    assert not og.eligibility("bond_month_end", "PDI", ledger=ledger)[0]
    record = {"strategy": "bond_month_end", "symbol": "PDI", "params": label(family.chosen), "cost_bps": 10.0,
              "verdict": "PAPER", "fingerprint": og.fingerprint(family, family.chosen, 10.0)}
    ledger.write_text(json.dumps(record) + "\n")
    assert og.eligibility("bond_month_end", "PDI", ledger=ledger)[0]
    ok, why = og.eligibility("bond_month_end", "PDI", [20.0] * 5, ledger=ledger)
    assert not ok and "--cost-bps 20" in why
    ledger.write_text(json.dumps({**record, "verdict": "SHADOW"}) + "\n")
    assert not og.eligibility("bond_month_end", "PDI", ledger=ledger)[0]
