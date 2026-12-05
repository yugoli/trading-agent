"""Idea queue with grading.

graded -> proposed (top of the pool) -> approved -> backtested -> paper -> retired
       -> shelved  (did not make the cut)          any owner-facing stage -> rejected

Every idea is graded on a fixed rubric. Only the best few are promoted to the owner,
and only the owner approves.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

IDEAS_FILE = Path("ideas.json")

# criterion -> weight. Each criterion is graded 0 (absent) to 5 (excellent).
RUBRIC = {
    "edge": 5,  # is there a named reason it makes money, and a named loser on the other side?
    "evidence": 5,  # out-of-sample or independent results published, honest about failures?
    "testability": 4,  # mechanical rules that fit our bars, data and long-only contract?
    "asymmetry": 3,  # defined exit and a payoff shape where wins can outsize losses?
    "novelty": 3,  # different bet from what is already tested or running?
}
MAX_GRADE = 5
PROMOTE_TOP = 3
MIN_PROMOTE_SCORE = 60.0  # out of 100; weaker ideas are never shown, even on a thin day

# status -> statuses it may move to
TRANSITIONS = {
    "graded": ("proposed", "shelved"),
    "proposed": ("approved", "backtested", "rejected"),
    "approved": ("backtested", "paper", "rejected"),
    "backtested": ("approved", "paper", "rejected"),
    "paper": ("retired",),
    "shelved": ("graded",),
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
    status: str = "graded"
    note: str = ""  # latest decision or backtest verdict
    grades: dict[str, int] = field(default_factory=dict)  # criterion -> 0..5
    rationale: str = ""  # one or two sentences justifying the grades


def score(grades: dict[str, int]) -> float:
    """Weighted grade as a percentage of the maximum. Ungraded ideas score 0."""
    if not grades:
        return 0.0
    earned = sum(weight * grades.get(name, 0) for name, weight in RUBRIC.items())
    return 100.0 * earned / (MAX_GRADE * sum(RUBRIC.values()))


def _check_grades(grades: dict[str, int]) -> None:
    if set(grades) != set(RUBRIC):
        raise IdeaError(f"grades must cover exactly: {', '.join(RUBRIC)}")
    bad = {name: value for name, value in grades.items() if not isinstance(value, int) or not 0 <= value <= MAX_GRADE}
    if bad:
        raise IdeaError(f"each grade must be a whole number 0..{MAX_GRADE}; got {bad}")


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
    if idea.status != "graded":
        raise IdeaError("new ideas enter the pool as graded")
    _check_grades(idea.grades)
    if any(existing.id == idea.id for existing in ideas):
        raise IdeaError(f"idea {idea.id!r} already exists")
    if any(existing.source == idea.source for existing in ideas):
        raise IdeaError(f"an idea from source {idea.source!r} was already proposed")
    return (*ideas, idea)


def _find(ideas: tuple[Idea, ...], idea_id: str) -> Idea:
    found = next((idea for idea in ideas if idea.id == idea_id), None)
    if found is None:
        raise IdeaError(f"no idea with id {idea_id!r}")
    return found


def grade_idea(ideas: tuple[Idea, ...], idea_id: str, grades: dict[str, int], rationale: str) -> tuple[Idea, ...]:
    """Grade an ungraded idea (rows from before grading existed) and put it in the pool."""
    current = _find(ideas, idea_id)
    if current.grades or current.status not in ("graded", "proposed"):
        raise IdeaError(f"idea {idea_id!r} is already graded or decided ({current.status})")
    _check_grades(grades)
    updated = replace(current, status="graded", grades=dict(grades), rationale=rationale)
    return tuple(updated if idea.id == idea_id else idea for idea in ideas)


def ranked(ideas: tuple[Idea, ...]) -> tuple[Idea, ...]:
    """Best score first; ties broken by id so the order is stable."""
    return tuple(sorted(ideas, key=lambda idea: (-score(idea.grades), idea.id)))


def promote(
    ideas: tuple[Idea, ...], top: int = PROMOTE_TOP, min_score: float = MIN_PROMOTE_SCORE
) -> tuple[Idea, ...]:
    """Decide the graded pool: the best `top` ideas at or above `min_score` are proposed
    to the owner, every other graded idea is shelved. Decided ideas are left alone."""
    pool = ranked(tuple(idea for idea in ideas if idea.status == "graded"))
    winners = {idea.id for idea in pool[:top] if score(idea.grades) >= min_score}
    return tuple(
        replace(idea, status="proposed" if idea.id in winners else "shelved") if idea.status == "graded" else idea
        for idea in ideas
    )


def unshelve(ideas: tuple[Idea, ...], min_score: float = MIN_PROMOTE_SCORE) -> tuple[Idea, ...]:
    """Return shelved ideas at or above `min_score` back to the graded pool so they can be promoted."""
    return tuple(
        replace(idea, status="graded") if idea.status == "shelved" and score(idea.grades) >= min_score else idea
        for idea in ideas
    )


def set_status(ideas: tuple[Idea, ...], idea_id: str, status: str, note: str = "") -> tuple[Idea, ...]:
    current = _find(ideas, idea_id)
    if status not in TRANSITIONS.get(current.status, ()) or current.status == "graded":
        allowed = "promotion decides it" if current.status == "graded" else ", ".join(TRANSITIONS[current.status]) or "nothing"
        raise IdeaError(f"idea {idea_id!r} is {current.status}; it can move to: {allowed}")
    updated = replace(current, status=status, note=note or current.note)
    return tuple(updated if idea.id == idea_id else idea for idea in ideas)
