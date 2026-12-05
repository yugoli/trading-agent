"""One graphic per idea: top = rule schematic, bottom = this-week event filter grid."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
SURFACE = "#fcfcfb"
LONG = "#2a78d6"
LONG_LIGHT = "#d6e6f8"
EVENT = "#eb6834"
SKIP_FILL = "#ecebe7"
plt.rcParams.update({
    "font.family": "Helvetica Neue", "font.size": 11, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "hatch.color": "#b9b8b2", "hatch.linewidth": 0.8,
})

DAYS = ["Mon 11/16", "Tue 11/17", "Wed 11/18", "Thu 11/19", "Fri 11/20",
        "Mon 11/23", "Tue 11/24", "Wed 11/25", "Fri 11/27"]


def grid(ax, symbols, cells, title):
    """cells: {(sym, day_idx): label} = skipped; missing = eligible."""
    ax.set_xlim(0, len(DAYS))
    ax.set_ylim(0, len(symbols))
    ax.invert_yaxis()
    for r, sym in enumerate(symbols):
        for c in range(len(DAYS)):
            label = cells.get((sym, c)) or cells.get(("*", c))
            if label:
                ax.add_patch(Rectangle((c + 0.04, r + 0.08), 0.92, 0.84, fc=SKIP_FILL, ec="none", hatch="///"))
                ax.text(c + 0.5, r + 0.5, label, ha="center", va="center", fontsize=8.5, color=INK, weight="bold")
            else:
                ax.add_patch(Rectangle((c + 0.04, r + 0.08), 0.92, 0.84, fc=LONG_LIGHT, ec="none"))
                ax.text(c + 0.5, r + 0.5, "trade", ha="center", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks([i + 0.5 for i in range(len(symbols))], symbols)
    ax.set_xticks([i + 0.5 for i in range(len(DAYS))], DAYS, fontsize=9)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc="left", fontsize=11, color=INK2, pad=26)
    ax.legend(handles=[Patch(fc=LONG_LIGHT, label="rule active (trades if signal fires)"),
                       Patch(fc=SKIP_FILL, hatch="///", label="event filter: skip")],
              loc="upper left", bbox_to_anchor=(0, -0.02), ncol=2, frameon=False, fontsize=9)


def header(fig, idea_id, title, sub):
    fig.text(0.04, 0.965, f"{idea_id}  {title}", fontsize=17, weight="bold", va="top")
    fig.text(0.04, 0.925, sub, fontsize=11, color=INK2, va="top")
    fig.text(0.96, 0.965, "schematic, not backtest", fontsize=9, color=MUTED, va="top", ha="right")


def idea_a():
    fig = plt.figure(figsize=(12, 8.2))
    header(fig, "2026-11-16-a", "Late-day gamma momentum",
           "Up > +0.5% vs prior close by 15:25 ET  ->  long 15:30 to 15:55, flat overnight")
    ax = fig.add_axes([0.07, 0.47, 0.88, 0.38])
    t = np.linspace(0, 390, 391)  # minutes after 9:30
    rng = np.random.default_rng(4)
    path = 0.15 + 0.0018 * t + np.cumsum(rng.normal(0, 0.035, t.size))
    path = path - path[0] + 0.15
    path[t >= 355] = path[355] + np.linspace(0, 0.25, (t >= 355).sum())
    ax.axhline(0, color=MUTED, lw=1)
    ax.text(2, 0.03, "prior close", color=MUTED, fontsize=9)
    ax.axhline(0.5, color=EVENT, lw=1.5, ls="--")
    ax.text(2, 0.53, "+0.5% trigger", color=INK, fontsize=9)
    ax.axvspan(360, 385, color=LONG, alpha=0.18, lw=0)
    ax.plot(t, path, color=INK, lw=2)
    ax.plot([355], [path[355]], "o", ms=9, mfc=EVENT, mec=SURFACE, mew=2)
    ax.annotate("15:25 check:\nabove trigger", (355, path[355]), (285, path[355] + 0.35),
                fontsize=9.5, arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    ax.text(372.5, 1.0, "LONG\n15:30-\n15:55", ha="center", va="center",
            fontsize=9.5, color=LONG, weight="bold")
    ticks = [0, 60, 120, 180, 240, 300, 360, 390]
    ax.set_xticks(ticks, ["9:30", "10:30", "11:30", "12:30", "13:30", "14:30", "15:30", "16:00"])
    ax.set_ylabel("% vs prior close")
    ax.set_xlim(0, 390)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    gax = fig.add_axes([0.07, 0.07, 0.88, 0.26])
    cells = {("SPY", 1): "NVDA AMC", ("QQQ", 1): "NVDA AMC",
             ("SPY", 2): "ANT prices", ("QQQ", 2): "ANT prices",
             ("SPY", 3): "ANT debut", ("QQQ", 3): "ANT debut",
             ("*", 8): "half-day"}
    grid(gax, ["SPY", "QQQ", "IWM", "DIA"], cells,
         "Event filter, next 9 sessions (FOMC days also skipped; 08:30 macro days traded, tested both ways)")
    fig.savefig(OUT / "2026-11-16-a.png", dpi=150)


def idea_b():
    fig = plt.figure(figsize=(12, 8.2))
    header(fig, "2026-11-16-b", "Overnight hold, intraday flat",
           "Buy 15:55 ET, sell 09:35 ET next day; flat through every regular session")
    ax = fig.add_axes([0.07, 0.50, 0.88, 0.33])
    # compressed clock: session 6.5h, overnight drawn as 3.5 units
    segs = [("session", 0, 6.5), ("overnight", 6.5, 10), ("session", 10, 16.5), ("overnight", 16.5, 20), ("session", 20, 26.5)]
    for kind, a, b in segs:
        if kind == "overnight":
            ax.add_patch(Rectangle((a - 0.08, 0.15), (b - a) + 0.16, 0.7, fc=LONG, alpha=0.9, ec="none"))
            ax.text((a + b) / 2, 0.5, "LONG\novernight", ha="center", va="center", color="white", weight="bold", fontsize=10)
        else:
            ax.add_patch(Rectangle((a, 0.15), b - a, 0.7, fc=SKIP_FILL, ec="none"))
            ax.text((a + b) / 2, 0.5, "flat (regular session)", ha="center", va="center", color=INK2, fontsize=10)
    for x, lab in [(6.42, "buy\n15:55"), (10.08, "sell\n09:35"), (16.42, "buy\n15:55"), (20.08, "sell\n09:35")]:
        ax.annotate(lab, (x, 0.85), (x, 1.12), ha="center", fontsize=9.5,
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1))
    ax.set_xlim(-0.3, 26.8)
    ax.set_ylim(0, 1.35)
    ax.set_yticks([])
    ax.set_xticks([3.25, 13.25, 23.25], ["Day 1", "Day 2", "Day 3"])
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    ax.text(0, -0.28, "Source result: overnight leg +4.34 bp/day NQ, +2.98 bp/day ES (2015-26). "
            "Cost at 2 bp/side = ~4 bp/day, about the whole premium.", transform=ax.transData,
            fontsize=9.5, color=INK2)
    gax = fig.add_axes([0.07, 0.07, 0.88, 0.26])
    cells = {("*", 0): "Retail 08:30", ("*", 6): "PCE/GDP", ("*", 7): "holiday", ("*", 8): "half-day"}
    for s in ("QQQ", "SPY", "XLK"):
        cells[(s, 1)] = "NVDA AMC"
        cells[(s, 2)] = "ANT debut"
    grid(gax, ["QQQ", "SPY", "IWM", "XLK"], cells,
         "Event filter, overnight hold starting each evening (skip = no hold into next morning)")
    fig.savefig(OUT / "2026-11-16-b.png", dpi=150)


def idea_c():
    fig = plt.figure(figsize=(12, 8.2))
    header(fig, "2026-11-16-c", "IBS close-near-low reversion",
           "Close in bottom 10% of day's range  ->  buy next open; sell when close > prior high, or after 10 sessions")
    ax = fig.add_axes([0.07, 0.47, 0.66, 0.38])
    o = [100, 100.6, 100.9, 100.4, 99.6, 98.3, 98.6, 99.4, 100.3, 100.8, 101.0]
    c = [100.6, 100.9, 100.4, 99.6, 98.3, 98.5, 99.4, 99.9, 101.4, 101.0, 101.3]
    h = [100.9, 101.2, 101.0, 100.6, 99.8, 98.9, 99.6, 100.1, 101.6, 101.5, 101.6]
    lo = [99.8, 100.4, 100.2, 99.4, 98.2, 98.0, 98.4, 99.2, 100.1, 100.6, 100.8]
    entry_bar, exit_bar = 4, 8
    for i in range(len(o)):
        held = entry_bar < i <= exit_bar
        col = LONG if held else MUTED
        ax.vlines(i, lo[i], h[i], color=col, lw=1.5)
        ax.add_patch(Rectangle((i - 0.3, min(o[i], c[i])), 0.6, max(abs(c[i] - o[i]), 0.04),
                               fc=col if c[i] < o[i] else SURFACE, ec=col, lw=1.5))
    ax.annotate("IBS = (C-L)/(H-L) = 0.06\nsignal at close", (entry_bar, c[entry_bar]), (0.6, 98.25),
                fontsize=9.5, arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    ax.plot([entry_bar + 1], [o[entry_bar + 1]], "o", ms=9, mfc=LONG, mec=SURFACE, mew=2)
    ax.annotate("buy next open", (entry_bar + 1, o[entry_bar + 1]), (entry_bar + 1.4, 97.7), fontsize=9.5,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    ax.hlines(h[exit_bar - 1], exit_bar - 1.4, exit_bar + 0.4, color=EVENT, ls="--", lw=1.5)
    ax.text(exit_bar - 1.45, h[exit_bar - 1] + 0.05, "D8 high = exit trigger", fontsize=9, ha="right", va="center")
    ax.annotate("close > prior high:\nsell next open", (exit_bar, c[exit_bar]), (exit_bar + 0.6, 101.9),
                fontsize=9.5, arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    ax.set_xticks(range(len(o)), [f"D{i+1}" for i in range(len(o))])
    ax.set_ylim(97.4, 102.4)
    ax.set_ylabel("price")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.text(len(o) - 0.6, 97.55, "blue = held  ·  time stop: 10 sessions", ha="right", fontsize=9, color=INK2)
    nax = fig.add_axes([0.76, 0.47, 0.2, 0.38])
    nax.axis("off")
    nax.text(0, 1, "Source (samedame, OOS\n2019-01 to 2026-09, net):", fontsize=10, color=INK2, va="top")
    for k, (v, lab) in enumerate([("0.97-1.01", "Sharpe"), ("13.7-15%", "CAGR"), ("-18%", "max drawdown"),
                                  ("73%", "win rate"), ("+0.68%", "avg trade")]):
        nax.text(0, 0.80 - k * 0.16, v, fontsize=16, weight="bold", va="top")
        nax.text(0, 0.72 - k * 0.16, lab, fontsize=9, color=INK2, va="top")
    gax = fig.add_axes([0.07, 0.07, 0.88, 0.26])
    cells = {}
    for s in ("SPY", "QQQ"):
        cells[(s, 0)] = "NVDA next"
        cells[(s, 1)] = "NVDA AMC"
        cells[(s, 2)] = "ANT"
    grid(gax, ["SPY", "QQQ", "IWM", "DIA"], cells,
         "Event filter on NEW entries at each close (open positions held; gap > 2x median also blocks)")
    fig.savefig(OUT / "2026-11-16-c.png", dpi=150)


idea_a()
idea_b()
idea_c()
print("ok", sorted(p.name for p in OUT.glob("*.png")))
