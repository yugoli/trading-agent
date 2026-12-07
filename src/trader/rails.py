"""Hash-locked risk rails and paper/live account guard.

Inspired by Kailua's rails.py + account_guard.py:
  - `config/rails.json` is verified against `config/rails.sha256` at startup. Any edit made without
    re-recording the owner hash (`trader rails lock`) raises RailsTampered and halts startup.
  - Paper mode is the default and refuses any non-paper account ID or non-paper broker endpoint.
  - Live mode requires FOUR independent keys so no single slip can trade real money:
      1. TRADER_ACCOUNT_MODE=live in the environment
      2. paper_only=false AND live_enabled=true in hash-locked config/rails.json
      3. live_account set to a non-paper account ID in config/rails.json
      4. TRADER_LIVE_ARM=REAL-MONEY-<live_account> in the environment
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from trader.risk import RiskLimits

RAILS_PATH = Path("config/rails.json")
RAILS_HASH_PATH = Path("config/rails.sha256")

MODE_ENV = "TRADER_ACCOUNT_MODE"
ARM_ENV = "TRADER_LIVE_ARM"
DEFAULT_PAPER_PREFIX = "PA"


class RailsTampered(RuntimeError):
    """Raised when config/rails.json does not match config/rails.sha256."""


class AccountGuardError(RuntimeError):
    """Raised on any paper/live account mismatch. Callers must never retry it."""


@dataclass(frozen=True)
class Rails:
    max_position_usd: float
    max_daily_loss_usd: float
    max_orders_per_day: int
    max_bar_age_s: float
    max_drawdown_usd: float
    paper_only: bool = True
    paper_account_prefix: str = DEFAULT_PAPER_PREFIX
    live_enabled: bool = False
    live_account: str = ""

    def __post_init__(self) -> None:
        if self.max_position_usd <= 0:
            raise ValueError(f"max_position_usd must be positive, got {self.max_position_usd}")
        if self.max_daily_loss_usd <= 0:
            raise ValueError(f"max_daily_loss_usd must be positive, got {self.max_daily_loss_usd}")
        if self.max_orders_per_day <= 0:
            raise ValueError(f"max_orders_per_day must be positive, got {self.max_orders_per_day}")
        if self.max_bar_age_s <= 0:
            raise ValueError(f"max_bar_age_s must be positive, got {self.max_bar_age_s}")
        if self.max_drawdown_usd <= 0:
            raise ValueError(f"max_drawdown_usd must be positive, got {self.max_drawdown_usd}")
        if self.max_daily_loss_usd > self.max_drawdown_usd:
            raise ValueError(
                f"max_daily_loss_usd ({self.max_daily_loss_usd}) cannot exceed max_drawdown_usd ({self.max_drawdown_usd})"
            )
        if not self.paper_account_prefix.strip():
            raise ValueError("paper_account_prefix must be non-empty")

    def to_risk_limits(self) -> RiskLimits:
        return RiskLimits(
            max_position_usd=self.max_position_usd,
            max_daily_loss_usd=self.max_daily_loss_usd,
            max_orders_per_day=self.max_orders_per_day,
            max_bar_age_s=self.max_bar_age_s,
            max_drawdown_usd=self.max_drawdown_usd,
        )


def rails_hash(path: Path = RAILS_PATH) -> str:
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def write_rails_hash(path: Path = RAILS_PATH, hash_path: Path = RAILS_HASH_PATH) -> str:
    """Record the owner-approved SHA-256 digest of `config/rails.json`."""
    # Validate contents before sealing the hash.
    load_rails(path=path, hash_path=hash_path, verify=False)
    digest = rails_hash(path)
    hash_path.parent.mkdir(parents=True, exist_ok=True)
    hash_path.write_text(digest + "\n")
    return digest


def load_rails(
    path: Path = RAILS_PATH,
    hash_path: Path = RAILS_HASH_PATH,
    verify: bool = True,
) -> Rails:
    if not path.exists():
        raise RailsTampered(f"rails file missing: {path}")
    if verify:
        expected = hash_path.read_text().strip() if hash_path.exists() else None
        actual = rails_hash(path)
        if expected != actual:
            raise RailsTampered(
                f"{path} hash {actual[:12]} != recorded {str(expected)[:12]}. "
                "Risk rails changed without owner re-recording the hash (`trader rails lock`); refusing to run."
            )
    try:
        raw = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise RailsTampered(f"invalid JSON in {path}: {error}") from error
    return Rails(
        max_position_usd=float(raw["max_position_usd"]),
        max_daily_loss_usd=float(raw["max_daily_loss_usd"]),
        max_orders_per_day=int(raw["max_orders_per_day"]),
        max_bar_age_s=float(raw["max_bar_age_s"]),
        max_drawdown_usd=float(raw["max_drawdown_usd"]),
        paper_only=bool(raw.get("paper_only", True)),
        paper_account_prefix=str(raw.get("paper_account_prefix", DEFAULT_PAPER_PREFIX)),
        live_enabled=bool(raw.get("live_enabled", False)),
        live_account=str(raw.get("live_account", "")),
    )


def resolve_limits(
    rails: Rails,
    env_limits: RiskLimits | None = None,
) -> tuple[RiskLimits, list[str]]:
    """Combine hash-locked rails with optional `.env` limits, always keeping the stricter cap."""
    rail_limits = rails.to_risk_limits()
    if env_limits is None:
        return rail_limits, []
    warnings: list[str] = []
    capped = {}
    for field in ("max_position_usd", "max_daily_loss_usd", "max_orders_per_day", "max_bar_age_s", "max_drawdown_usd"):
        ev = getattr(env_limits, field)
        rv = getattr(rail_limits, field)
        if ev > rv:
            warnings.append(
                f".env {field}={ev} exceeds hash-locked rail {rv}; clamping to {rv} "
                "(update config/rails.json and run `trader rails lock` if intentional)"
            )
        capped[field] = min(ev, rv)
    return RiskLimits(
        max_position_usd=float(capped["max_position_usd"]),
        max_daily_loss_usd=float(capped["max_daily_loss_usd"]),
        max_orders_per_day=int(capped["max_orders_per_day"]),
        max_bar_age_s=float(capped["max_bar_age_s"]),
        max_drawdown_usd=float(capped["max_drawdown_usd"]),
    ), warnings


# --- account guard -------------------------------------------------------------------------


def arm_phrase(live_account: str) -> str:
    return f"REAL-MONEY-{live_account}"


def account_mode(env: Mapping[str, str] | None = None) -> str:
    source = os.environ if env is None else env
    mode = str(source.get(MODE_ENV, "paper") or "paper").strip().lower()
    if mode not in ("paper", "live"):
        raise AccountGuardError(f"{MODE_ENV}={mode!r}; must be 'paper' or 'live'")
    return mode


def is_paper_account(account_number: str, prefix: str = DEFAULT_PAPER_PREFIX) -> bool:
    return bool(account_number) and str(account_number).upper().startswith(prefix.upper())


def check_account_config(rails: Rails, env: Mapping[str, str] | None = None) -> str:
    """Pre-connect guard: returns 'paper' or 'live', or raises AccountGuardError."""
    source = os.environ if env is None else env
    mode = account_mode(source)
    if mode == "paper":
        return "paper"
    if rails.paper_only or not rails.live_enabled:
        raise AccountGuardError("live mode refused: rails.json has paper_only=true or live_enabled=false")
    if not rails.live_account or is_paper_account(rails.live_account, rails.paper_account_prefix):
        raise AccountGuardError(
            f"live mode refused: rails.live_account {rails.live_account!r} is missing or a paper ID"
        )
    if source.get(ARM_ENV, "") != arm_phrase(rails.live_account):
        raise AccountGuardError(
            f"live mode refused: {ARM_ENV} does not match arm phrase for {rails.live_account}"
        )
    return "live"


def check_broker_login(
    mode: str,
    rails: Rails,
    *,
    account_number: str,
    base_url: str = "",
) -> None:
    """Post-connect guard: verify broker account ID and endpoint match paper/live mode."""
    acct = str(account_number or "").strip()
    if not acct:
        raise AccountGuardError("broker returned empty account_number")
    url_lower = str(base_url or "").lower()
    if mode == "paper":
        if not is_paper_account(acct, rails.paper_account_prefix):
            raise AccountGuardError(
                f"paper mode refused: account {acct!r} does not start with {rails.paper_account_prefix!r}"
            )
        if url_lower and "paper" not in url_lower:
            raise AccountGuardError(f"paper mode refused: client endpoint {base_url!r} is not a paper URL")
        return
    if is_paper_account(acct, rails.paper_account_prefix):
        raise AccountGuardError(f"live mode refused: broker connected to paper account {acct!r}")
    if acct != rails.live_account:
        raise AccountGuardError(f"live mode refused: account {acct!r} != configured live_account {rails.live_account!r}")
    if url_lower and "paper" in url_lower:
        raise AccountGuardError(f"live mode refused: client endpoint {base_url!r} is a paper URL")
