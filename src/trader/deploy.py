"""The list of strategies running on the paper account. One strategy per symbol, because
Alpaca keeps a single position per symbol and two strategies would fight over it."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

DEPLOYMENTS_FILE = Path("deployments.json")


class DeployError(ValueError):
    pass


@dataclass(frozen=True)
class Deployment:
    strategy: str
    symbol: str
    size: float  # fraction of MAX_POSITION_USD, from the sizing table
    short_symbol: str | None = None  # optional inverse ETF for signed pair strategies (e.g. TSLQ, PSQ, SH)
    mode: str = "paper"  # "shadow": journal signals, never open a position, still exit one already held

    def __post_init__(self) -> None:
        if self.mode not in ("paper", "shadow"):
            raise DeployError(f"{self.symbol}: mode must be paper or shadow, got {self.mode!r}")

    @property
    def is_shadow(self) -> bool:
        return self.mode == "shadow"

    @property
    def symbols(self) -> tuple[str, ...]:
        return (self.symbol, self.short_symbol) if self.short_symbol else (self.symbol,)


def load_deployments(path: Path = DEPLOYMENTS_FILE) -> tuple[Deployment, ...]:
    if not path.exists():
        return ()
    try:
        return tuple(Deployment(**item) for item in json.loads(path.read_text()))
    except (json.JSONDecodeError, TypeError) as error:
        raise DeployError(f"cannot read {path}: {error}") from error


def save_deployments(path: Path, deployments: tuple[Deployment, ...]) -> None:
    rows = []
    for d in deployments:
        row = asdict(d)
        if row["short_symbol"] is None:
            del row["short_symbol"]
        if row["mode"] == "paper":
            del row["mode"]
        rows.append(row)
    path.write_text(json.dumps(rows, indent=2) + "\n")


def add_deployment(
    deployments: tuple[Deployment, ...], new: Deployment, known: set[str]
) -> tuple[Deployment, ...]:
    short_sym = new.short_symbol.upper().strip() if new.short_symbol else None
    new = Deployment(new.strategy, new.symbol.upper().strip(), new.size, short_sym, new.mode)
    if new.strategy not in known:
        raise DeployError(f"unknown strategy {new.strategy!r}")
    if not 0 < new.size <= 1:
        raise DeployError(f"size must be in (0, 1], got {new.size}")
    if short_sym and short_sym == new.symbol:
        raise DeployError(f"short_symbol {short_sym} must differ from symbol {new.symbol}")
    for sym in new.symbols:
        taken = next((d for d in deployments if sym in d.symbols), None)
        if taken:
            raise DeployError(f"{sym} is already traded by {taken.strategy}; remove it first")
    return (*deployments, new)


def remove_deployment(deployments: tuple[Deployment, ...], symbol: str) -> tuple[Deployment, ...]:
    symbol = symbol.upper()
    if not any(symbol in d.symbols for d in deployments):
        raise DeployError(f"nothing deployed on {symbol}")
    return tuple(d for d in deployments if symbol not in d.symbols)


def shadow_deployment(deployments: tuple[Deployment, ...], symbol: str) -> tuple[Deployment, ...]:
    """Stop new entries on `symbol` but keep logging its signals and managing any open position to its exit."""
    symbol = symbol.upper()
    if not any(symbol in d.symbols for d in deployments):
        raise DeployError(f"nothing deployed on {symbol}")
    return tuple(replace(d, mode="shadow") if symbol in d.symbols else d for d in deployments)
