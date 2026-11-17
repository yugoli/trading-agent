"""Idea queue: proposed -> approved -> backtested -> paper -> retired. Only the owner approves."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

IDEAS_FILE = Path("ideas.json")

# status -> statuses it may move to
TRANSITIONS = {
    "proposed": ("approved", "rejected"),
    "approved": ("backtested", "rejected"),
    "backtested": ("paper", "rejected"),
    "paper": ("retired",),
    "rejected": (),
    "retired": (),
}


class IdeaError(ValueError):
    pass


@dataclass(frozen=True)
class Idea:
    id: str
    created: str  # YYYY-MM-DD
    title: str
    source: str  # repo URL, paper, or script the rules come from
    edge: str  # why it should work and who is on the other side
    rules: str  # entry/exit rules in plain words
    symbols: tuple[str, ...]
    status: str = "proposed"
    note: str = ""  # latest decision or backtest verdict


def load_ideas(path: Path = IDEAS_FILE) -> tuple[Idea, ...]:
    if not path.exists():
        return ()
    try:
        raw = json.loads(path.read_text())
        return tuple(Idea(**{**item, "symbols": tuple(item["symbols"])}) for item in raw)
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise IdeaError(f"cannot read {path}: {error}") from error


def save_ideas(path: Path, ideas: tuple[Idea, ...]) -> None:
    path.write_text(json.dumps([asdict(idea) for idea in ideas], indent=2) + "\n")


def add_idea(ideas: tuple[Idea, ...], idea: Idea) -> tuple[Idea, ...]:
    if not idea.id.strip() or not idea.title.strip():
        raise IdeaError("idea needs an id and a title")
    if not idea.edge.strip():
        raise IdeaError("idea must state its edge")
    if idea.status != "proposed":
        raise IdeaError("new ideas start as proposed")
    if any(existing.id == idea.id for existing in ideas):
        raise IdeaError(f"idea {idea.id!r} already exists")
    if any(existing.source == idea.source for existing in ideas):
        raise IdeaError(f"an idea from source {idea.source!r} was already proposed")
    return (*ideas, idea)


def set_status(ideas: tuple[Idea, ...], idea_id: str, status: str, note: str = "") -> tuple[Idea, ...]:
    current = next((idea for idea in ideas if idea.id == idea_id), None)
    if current is None:
        raise IdeaError(f"no idea with id {idea_id!r}")
    if status not in TRANSITIONS.get(current.status, ()):
        allowed = ", ".join(TRANSITIONS[current.status]) or "nothing"
        raise IdeaError(f"idea {idea_id!r} is {current.status}; it can move to: {allowed}")
    updated = replace(current, status=status, note=note or current.note)
    return tuple(updated if idea.id == idea_id else idea for idea in ideas)
