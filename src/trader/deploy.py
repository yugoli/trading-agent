"""The list of strategies running on the paper account. One strategy per symbol, because
Alpaca keeps a single position per symbol and two strategies would fight over it."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

DEPLOYMENTS_FILE = Path("deployments.json")


class DeployError(ValueError):
    pass


@dataclass(frozen=True)
class Deployment:
    strategy: str
    symbol: str
    size: float  # fraction of MAX_POSITION_USD, from the sizing table


def load_deployments(path: Path = DEPLOYMENTS_FILE) -> tuple[Deployment, ...]:
    if not path.exists():
        return ()
    try:
        return tuple(Deployment(**item) for item in json.loads(path.read_text()))
    except (json.JSONDecodeError, TypeError) as error:
        raise DeployError(f"cannot read {path}: {error}") from error


def save_deployments(path: Path, deployments: tuple[Deployment, ...]) -> None:
    path.write_text(json.dumps([asdict(d) for d in deployments], indent=2) + "\n")


def add_deployment(
    deployments: tuple[Deployment, ...], new: Deployment, known: set[str]
) -> tuple[Deployment, ...]:
    new = Deployment(new.strategy, new.symbol.upper(), new.size)
    if new.strategy not in known:
        raise DeployError(f"unknown strategy {new.strategy!r}")
    if not 0 < new.size <= 1:
        raise DeployError(f"size must be in (0, 1], got {new.size}")
    taken = next((d for d in deployments if d.symbol == new.symbol), None)
    if taken:
        raise DeployError(f"{new.symbol} is already traded by {taken.strategy}; remove it first")
    return (*deployments, new)


def remove_deployment(deployments: tuple[Deployment, ...], symbol: str) -> tuple[Deployment, ...]:
    symbol = symbol.upper()
    if not any(d.symbol == symbol for d in deployments):
        raise DeployError(f"nothing deployed on {symbol}")
    return tuple(d for d in deployments if d.symbol != symbol)
