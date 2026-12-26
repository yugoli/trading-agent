"""Idea queue with grading.

graded -> proposed (top of the pool) -> approved -> backtested -> paper -> retired
       -> shelved  (did not make the cut)          any owner-facing stage -> rejected

Every idea is graded on a fixed rubric. Only the best few are promoted to the owner,
and only the owner approves.
"""

from __future__ import annotations

import difflib
import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

IDEAS_FILE = Path("ideas.json")
REJECTED_LOG_FILE = Path("REJECTED.md")

_TITLE_STOPWORDS = frozenset({
    "the", "a", "an", "of", "on", "in", "for", "to", "and", "or", "with", "after",
    "by", "at", "from", "into", "via", "vs", "is", "be", "long", "short", "signed",
    "rth", "23x5", "extended", "5m", "15m", "1h", "1d", "etf", "etfs", "daily",
    "intraday", "strategy",
})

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
    capacity_moat: str = ""  # why $500M+ funds skip it (ADV cap, <$2B cap, odd-lot, mandate exclusion)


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


def _title_tokens(title: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", title.lower())
    return {w for w in words if len(w) >= 2 and w not in _TITLE_STOPWORDS}


def find_similar_ideas(
    ideas: tuple[Idea, ...],
    title: str,
    symbols: Sequence[str] = (),
    *,
    min_similarity: float = 0.60,
) -> list[tuple[Idea, float]]:
    """Return prior ideas whose normalized title tokens closely match `title`."""
    t1 = _title_tokens(title)
    if not t1:
        return []
    s1 = {s.upper().strip() for s in symbols if s.strip()}
    t1_str = " ".join(sorted(t1))
    matches: list[tuple[Idea, float]] = []
    for existing in ideas:
        t2 = _title_tokens(existing.title)
        if not t2:
            continue
        union = t1 | t2
        inter = len(t1 & t2)
        tok_j = inter / len(union) if union else 0.0
        min_len = min(len(t1), len(t2))
        containment = (inter / min_len) * 0.85 if inter >= 3 and min_len >= 3 else 0.0
        seq = difflib.SequenceMatcher(None, t1_str, " ".join(sorted(t2))).ratio()
        title_sim = max(tok_j, seq * 0.85, containment)
        s2 = {s.upper().strip() for s in existing.symbols if s.strip()}
        if s1 and s2 and not (s1 & s2):
            effective_thresh = max(min_similarity, 0.75)
        else:
            effective_thresh = min_similarity
        if title_sim >= effective_thresh:
            matches.append((existing, round(title_sim, 3)))
    matches.sort(key=lambda pair: (-pair[1], pair[0].id))
    return matches


def add_idea(
    ideas: tuple[Idea, ...],
    idea: Idea,
    *,
    check_similar: bool = False,
    min_similarity: float = 0.65,
    require_capacity_moat: bool = False,
) -> tuple[Idea, ...]:
    if not idea.id.strip() or not idea.title.strip():
        raise IdeaError("idea needs an id and a title")
    if not idea.edge.strip():
        raise IdeaError("idea must state its edge")
    if require_capacity_moat and not idea.capacity_moat.strip():
        raise IdeaError(
            "idea must state why large funds skip it (--capacity-moat: ADV cap, <$2B cap, odd-lot cap, mandate exclusion)"
        )
    if idea.status != "graded":
        raise IdeaError("new ideas enter the pool as graded")
    _check_grades(idea.grades)
    if any(existing.id == idea.id for existing in ideas):
        raise IdeaError(f"idea {idea.id!r} already exists")
    if any(existing.source == idea.source for existing in ideas):
        raise IdeaError(f"an idea from source {idea.source!r} was already proposed")
    if check_similar:
        similar = find_similar_ideas(ideas, idea.title, idea.symbols, min_similarity=min_similarity)
        if similar:
            top, sim = similar[0]
            note = f" | note: {top.note[:120]}" if top.note else ""
            raise IdeaError(
                f"similar idea already exists: {top.id} [{top.status}] '{top.title}' (sim={sim:.2f}){note}"
            )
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


def record_rejected(
    ideas: tuple[Idea, ...],
    idea: Idea,
    *,
    check_similar: bool = False,
    min_similarity: float = 0.65,
) -> tuple[Idea, ...]:
    """Record an ad-hoc/standalone rejected strategy directly into ideas.json as rejected."""
    if not idea.id.strip() or not idea.title.strip():
        raise IdeaError("rejected idea needs an id and a title")
    if not idea.note.strip():
        raise IdeaError("rejected idea must include a note stating why it failed")
    if any(existing.id == idea.id for existing in ideas):
        raise IdeaError(f"idea {idea.id!r} already exists")
    if check_similar:
        similar = find_similar_ideas(ideas, idea.title, idea.symbols, min_similarity=min_similarity)
        if similar:
            top, sim = similar[0]
            note = f" | note: {top.note[:120]}" if top.note else ""
            raise IdeaError(
                f"similar idea already exists: {top.id} [{top.status}] '{top.title}' (sim={sim:.2f}){note}"
            )
    entry = replace(idea, status="rejected")
    return (*ideas, entry)


def _md_cell(text: str) -> str:
    return " ".join((text or "").split()).replace("|", "\\|")


def render_rejected_log(ideas: tuple[Idea, ...]) -> str:
    """Render all rejected ideas (pipeline + ad-hoc) as a scannable Markdown graveyard."""
    rejected = sorted(
        (i for i in ideas if i.status == "rejected"),
        key=lambda i: (i.created, i.id),
        reverse=True,
    )
    lines = [
        "# Rejected Ideas Log",
        "",
        f"Total rejected: **{len(rejected)}** (auto-generated from `ideas.json` — do not edit by hand).",
        "",
        "Before testing or proposing any strategy, check this log or run:",
        "```bash",
        'uv run trader ideas check --title "<candidate title>" --symbols "SPY,QQQ"',
        "```",
        "",
        "To record a rejected ad-hoc research test directly:",
        "```bash",
        'uv run trader ideas log-reject --id YYYY-MM-DD-adhoc-<slug> --title "..." --symbols "SPY" --source "..." --note "REJECT: ..."',
        "```",
        "",
        "| Date | ID | Idea | Symbols | Why Rejected |",
        "|---|---|---|---|---|",
    ]
    for item in rejected:
        syms = ", ".join(item.symbols) if item.symbols else "—"
        reason = _md_cell(item.note or item.rationale or "rejected (no note)")
        title = _md_cell(item.title)
        lines.append(f"| {_md_cell(item.created)} | `{_md_cell(item.id)}` | {title} | {_md_cell(syms)} | {reason} |")
    return "\n".join(lines) + "\n"


def sync_rejected_log(ideas: tuple[Idea, ...], path: Path = REJECTED_LOG_FILE) -> Path:
    """Write REJECTED.md from the current ideas tuple."""
    path.write_text(render_rejected_log(ideas))
    return path
