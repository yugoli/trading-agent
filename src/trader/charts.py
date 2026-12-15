"""Static PNG charts for emails and reports: idea ranking, top-idea scorecards, equity curves."""

from __future__ import annotations

import math
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: these run from scheduled jobs
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from trader.ideas import MAX_GRADE, RUBRIC, Idea, ranked, score  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES_1 = "#2a78d6"  # blue: queued for backtest / strategy curve
SERIES_2 = "#eb6834"  # orange: the benchmark
WINNER = "#1f9d55"  # green: passed backtest (PAPER winner)
REJECTED = "#d64545"  # red: failed backtest (rejected)
NEUTRAL = "#c3c2b7"  # shelved / context
DPI = 160

CRITERION_LABELS = {
    "edge": "Edge named",
    "evidence": "Evidence",
    "testability": "Testable",
    "asymmetry": "Asymmetry",
    "novelty": "New bet",
}
SHOWN_STATUSES = ("backtested", "approved", "paper", "rejected", "proposed", "shelved", "graded")
_WINNER_STATUSES = ("backtested", "approved", "paper")
_POST_BACKTEST_STATUSES = (*_WINNER_STATUSES, "rejected")


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK_MUTED, length=0, labelsize=9)


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def _short(text: str, width: int) -> str:
    return textwrap.shorten(text, width=width, placeholder="…")


def _bar_style(status: str, post_backtest: bool) -> tuple[str, str]:
    if not post_backtest:
        return (SERIES_1, "backtest") if status == "proposed" else (NEUTRAL, "shelved")
    if status in _WINNER_STATUSES:
        return WINNER, "PAPER WINNER"
    if status == "rejected":
        return REJECTED, "rejected"
    if status == "proposed":
        return SERIES_1, "queued"
    return NEUTRAL, "shelved"


def ranking_chart(ideas: tuple[Idea, ...], path: Path) -> None:
    """Every graded idea in the batch, best first, colored by rubric screen or final backtest verdict."""
    pool = ranked(tuple(i for i in ideas if i.status in SHOWN_STATUSES and i.grades))
    if not pool:
        raise ValueError("no graded ideas to chart")
    post_backtest = any(i.status in _POST_BACKTEST_STATUSES for i in pool)
    labels = [_short(i.title, 38) for i in pool]
    scores = [score(i.grades) for i in pool]
    styles = [_bar_style(i.status, post_backtest) for i in pool]
    colors = [color for color, _ in styles]
    tags = [tag for _, tag in styles]

    fig, ax = plt.subplots(figsize=(8.6, 0.5 * len(pool) + 1.6), facecolor=SURFACE)
    _style(ax)
    bars = ax.barh(labels, scores, color=colors, height=0.55)
    ax.invert_yaxis()
    ax.set_xlim(0, 118 if post_backtest else 108)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelcolor=INK, labelsize=10)
    for bar, value, tag in zip(bars, scores, tags):
        text = f"{value:.0f} ({tag})" if post_backtest else f"{value:.0f}"
        ax.text(value + 1.5, bar.get_y() + bar.get_height() / 2, text, va="center", color=INK, fontsize=9.5)
    ax.set_xlabel("Rubric score out of 100 (pre-backtest screen)", color=INK_SECONDARY, fontsize=9)
    if post_backtest:
        winners = sum(i.status in _WINNER_STATUSES for i in pool)
        rejected = sum(i.status == "rejected" for i in pool)
        ax.set_title(
            f"Backtest results: {winners} PAPER winner{'s' if winners != 1 else ''}, {rejected} rejected ({len(pool)} scouted)",
            loc="left", color=INK, fontsize=12.5, fontweight="bold", pad=22,
        )
        ax.text(
            0, 1.03,
            "Green = passed backtest (ready for deploy). Red = failed backtest (not traded). Grey = shelved.",
            transform=ax.transAxes, color=INK_SECONDARY, fontsize=9,
        )
    else:
        queued = sum(i.status == "proposed" for i in pool)
        ax.set_title(
            f"Rubric screen: {queued} of {len(pool)} queued for backtest",
            loc="left", color=INK, fontsize=13, fontweight="bold", pad=22,
        )
        ax.text(
            0, 1.03,
            "Blue = sent to auto-backtest (score >= 60). Grey = shelved (not tested).",
            transform=ax.transAxes, color=INK_SECONDARY, fontsize=9,
        )
    _save(fig, path)


def top_ideas_chart(ideas: tuple[Idea, ...], path: Path) -> None:
    """One scorecard panel per promoted idea: grade on each rubric criterion."""
    top = ranked(tuple(i for i in ideas if i.status == "proposed" and i.grades))
    if not top:
        raise ValueError("no promoted ideas to chart")
    names = list(RUBRIC)
    labels = [f"{CRITERION_LABELS[name]} (x{RUBRIC[name]})" for name in names]

    ncols = min(3, len(top))
    nrows = math.ceil(len(top) / ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.2 * ncols, 3.4 * nrows), facecolor=SURFACE, sharey=True, squeeze=False
    )
    flat_axes = list(axes.flat)
    for ax, idea in zip(flat_axes, top):
        _style(ax)
        values = [idea.grades[name] for name in names]
        bars = ax.barh(labels, values, color=SERIES_1, height=0.55)
        ax.invert_yaxis()
        ax.set_xlim(0, MAX_GRADE + 0.6)
        ax.set_xticks(range(MAX_GRADE + 1))
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", labelcolor=INK, labelsize=9)
        for bar, value in zip(bars, values):
            ax.text(value + 0.12, bar.get_y() + bar.get_height() / 2, str(value), va="center", color=INK, fontsize=9)
        ax.set_title(
            f"{_short(idea.title, 30)}\n{score(idea.grades):.0f} / 100", loc="left", color=INK, fontsize=11, fontweight="bold"
        )
        ax.set_xlabel("Grade 0 to 5", color=INK_SECONDARY, fontsize=9)
    for ax in flat_axes[len(top) :]:
        ax.axis("off")
    fig.tight_layout(w_pad=2.5, h_pad=2.0)
    _save(fig, path)


def equity_chart(strategy: pd.Series, benchmark: pd.Series, holdout_start: pd.Timestamp, title: str, path: Path) -> None:
    """Strategy vs buy-and-hold, both indexed to 100, with the untouched holdout period marked."""
    fig, ax = plt.subplots(figsize=(9, 4.4), facecolor=SURFACE)
    _style(ax)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.axvspan(holdout_start, max(strategy.index[-1], benchmark.index[-1]), color=GRID, alpha=0.45, linewidth=0)
    ax.axhline(100, color=AXIS, linewidth=0.8)
    for series, color, name in ((benchmark, SERIES_2, "Buy & hold"), (strategy, SERIES_1, "Strategy")):
        ax.plot(series.index, series.values, color=color, linewidth=2, label=name)
        change = series.iloc[-1] - 100
        ax.annotate(
            f" {name} {change:+.1f}%", (series.index[-1], series.iloc[-1]), color=INK, fontsize=9, va="center",
            annotation_clip=False,
        )
    ax.text(
        holdout_start, 1.0, " holdout (not used for tuning)", transform=ax.get_xaxis_transform(), color=INK_SECONDARY,
        fontsize=9, va="top",
    )
    ax.set_ylabel("Start = 100", color=INK_SECONDARY, fontsize=9)
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK)
    ax.set_title(title, loc="left", color=INK, fontsize=13, fontweight="bold")
    fig.autofmt_xdate()
    _save(fig, path)
