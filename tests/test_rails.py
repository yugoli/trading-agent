"""Tests for hash-locked risk rails and paper/live account guard."""

from __future__ import annotations

import json

import pytest

from trader.rails import (
    ARM_ENV,
    MODE_ENV,
    AccountGuardError,
    Rails,
    RailsTampered,
    arm_phrase,
    check_account_config,
    check_broker_login,
    load_rails,
    resolve_limits,
    write_rails_hash,
)
from trader.risk import RiskLimits


def _write_sample_rails(tmp_path, **overrides):
    data = {
        "max_position_usd": 1000.0,
        "max_daily_loss_usd": 50.0,
        "max_orders_per_day": 10,
        "max_bar_age_s": 120.0,
        "max_drawdown_usd": 100.0,
        "paper_only": True,
        "paper_account_prefix": "PA",
        "live_enabled": False,
        "live_account": "",
    }
    data.update(overrides)
    rp = tmp_path / "rails.json"
    hp = tmp_path / "rails.sha256"
    rp.write_text(json.dumps(data, indent=2) + "\n")
    return rp, hp


def test_rails_hash_lock_and_tamper_detection(tmp_path):
    rp, hp = _write_sample_rails(tmp_path)
    # Missing hash file must refuse to run
    with pytest.raises(RailsTampered):
        load_rails(rp, hp, verify=True)

    digest = write_rails_hash(rp, hp)
    assert len(digest) == 64
    rails = load_rails(rp, hp, verify=True)
    assert rails.max_position_usd == 1000.0 and rails.paper_only is True

    # Any edit without re-hashing must fail closed
    rp.write_text(rp.read_text().replace("1000.0", "5000.0"))
    with pytest.raises(RailsTampered, match="hash"):
        load_rails(rp, hp, verify=True)


def test_resolve_limits_clamps_env_to_hash_locked_ceiling():
    rails = Rails(1000.0, 50.0, 10, 120.0, 100.0)
    # Tighter env cap is honored; looser env cap is clamped with warning
    env_limits = RiskLimits(max_position_usd=5000.0, max_daily_loss_usd=25.0, max_orders_per_day=20, max_bar_age_s=60.0, max_drawdown_usd=100.0)
    resolved, warnings = resolve_limits(rails, env_limits)
    assert resolved.max_position_usd == 1000.0
    assert resolved.max_daily_loss_usd == 25.0
    assert resolved.max_orders_per_day == 10
    assert resolved.max_bar_age_s == 60.0
    assert len(warnings) == 2


def test_account_guard_paper_default_and_login_checks():
    rails = Rails(1000.0, 50.0, 10, 120.0, 100.0)
    assert check_account_config(rails, {}) == "paper"
    check_broker_login("paper", rails, account_number="PA31234567", base_url="https://paper-api.alpaca.markets")

    with pytest.raises(AccountGuardError, match="does not start with"):
        check_broker_login("paper", rails, account_number="123456789", base_url="https://paper-api.alpaca.markets")
    with pytest.raises(AccountGuardError, match="not a paper URL"):
        check_broker_login("paper", rails, account_number="PA31234567", base_url="https://api.alpaca.markets")


def test_account_guard_live_requires_all_four_keys():
    # Key 1 only (env) fails because rails has paper_only=True
    paper_rails = Rails(1000.0, 50.0, 10, 120.0, 100.0)
    with pytest.raises(AccountGuardError, match="paper_only"):
        check_account_config(paper_rails, {MODE_ENV: "live"})

    # Keys 1-3 without arm phrase fails
    live_rails = Rails(1000.0, 50.0, 10, 120.0, 100.0, paper_only=False, live_enabled=True, live_account="LV999999")
    with pytest.raises(AccountGuardError, match="arm phrase"):
        check_account_config(live_rails, {MODE_ENV: "live"})

    # All 4 keys pass
    env = {MODE_ENV: "live", ARM_ENV: arm_phrase("LV999999")}
    assert check_account_config(live_rails, env) == "live"
    check_broker_login("live", live_rails, account_number="LV999999", base_url="https://api.alpaca.markets")

    # Live mode refuses paper login or paper URL
    with pytest.raises(AccountGuardError, match="paper account"):
        check_broker_login("live", live_rails, account_number="PA999999", base_url="https://api.alpaca.markets")
    with pytest.raises(AccountGuardError, match="paper URL"):
        check_broker_login("live", live_rails, account_number="LV999999", base_url="https://paper-api.alpaca.markets")
