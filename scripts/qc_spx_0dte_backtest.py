"""QuantConnect LEAN Python algorithm: 4-Strategy SPXW 0DTE Credit Spread Backtest.

Paste this entire file into a new QuantConnect Python project (`main.py`) and click Backtest.

Faithfully tests the 4-strategy SPXW 0DTE system on real 1-min SPXW quotes (May 2022 - Apr 2026):
  - trend_put:     spot > ORH, EMA20 rising   -> 20d put spread,  50-pt wing, 150% credit stop
  - trend_call:    spot < ORL, EMA20 falling  -> 20d call spread, 50-pt wing, 150% credit stop
  - range_condor:  inside OR, tight range     -> 20d iron condor, 50-pt wing, 100% credit stop
  - reversal_fade: extreme move + 3-bar stall -> 20d reversal spread, 50-pt wing, NO STOP

Accounting is done directly on 1-min bid/ask quotes (sell at bid, buy at ask, $1.20/leg fee,
fixed 1 contract per entry, no reinvestment) to avoid LEAN mid-fill distortion and maximize speed.

Stress-test knobs at the top of the class:
  - STOP_SLIPPAGE_SHOCK = 0.00 (baseline) -> re-run with 0.50 and 1.00 to test fast-tape slippage.
  - WING_WIDTH = 50.0 (or 100.0).
"""

from __future__ import annotations

import datetime as dt
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from AlgorithmImports import *  # noqa: F401, F403


@dataclass
class Trade:
    trade_id: int
    date: str
    strategy: str
    kind: str  # put_spread | call_spread | iron_condor
    opened_at: str
    entry_spot: float
    width: float
    num_legs: int
    entry_credit: float  # $/share natural credit (short bid - long ask)
    entry_comm: float
    stop_mult: float | None  # e.g. 1.0, 1.5, 4.0, or None
    max_loss_usd: float
    # Leg symbols & strikes: role -> (Symbol, strike)
    legs: dict[str, tuple[Any, float]] = field(default_factory=dict)
    status: str = "open"  # open | stopped | expired
    closed_at: str = ""
    close_debit: float = 0.0
    close_comm: float = 0.0
    pnl_usd: float = 0.0
    mae_debit: float = 0.0


class SpxZeroDteCreditSpreads(QCAlgorithm):
    # --- Configurable Parameters ---
    START_DATE = (2022, 5, 16)  # SPXW daily expirations began May 2022
    END_DATE = (2026, 4, 30)
    OOS_SPLIT_DATE = "2025-01-01"

    WING_WIDTH = 50.0  # 50 or 100 SPX points
    TARGET_DELTA = 0.20
    MIN_DELTA = 0.15
    MAX_DELTA = 0.25

    COMMISSION_PER_LEG = 1.20
    CONTRACT_MULT = 100.0
    STOP_SLIPPAGE_SHOCK = 0.00  # Set to 0.50 or 1.00 ($/share) for fast-tape stop stress test

    MAX_ENTRIES_PER_STRATEGY_PER_DAY = 2
    COOLDOWN_MINUTES = 45

    def initialize(self) -> None:
        self.set_start_date(*self.START_DATE)
        self.set_end_date(*self.END_DATE)
        self.set_cash(100_000)

        self.spx = self.add_index("SPX", Resolution.MINUTE)
        self.spx_symbol = self.spx.symbol

        opt = self.add_index_option(self.spx_symbol, "SPXW", Resolution.MINUTE)
        opt.set_filter(lambda u: u.include_weeklys().expiration(0, 0).strikes(-25, 25))
        opt.price_model = OptionPriceModels.black_scholes()
        self.opt_symbol = opt.symbol

        # Intraday state (reset each trading day)
        self._cur_date: str = ""
        self._day_open: float = 0.0
        self._or_high: float = 0.0
        self._or_low: float = float("inf")
        self._day_high: float = 0.0
        self._day_low: float = float("inf")
        self._closes: list[float] = []
        self._ema20: list[float] = []
        self._last_spot: float = 0.0

        # Trade & accounting state
        self._next_id: int = 1
        self._open_trades: list[Trade] = []
        self._closed_trades: list[Trade] = []
        self._daily_pnl: dict[str, float] = defaultdict(float)
        self._peak_margin_usd: float = 0.0
        self._daily_entries: dict[str, list[dt.datetime]] = defaultdict(list)

    def _reset_day(self, date_str: str) -> None:
        self._cur_date = date_str
        self._day_open = 0.0
        self._or_high = 0.0
        self._or_low = float("inf")
        self._day_high = 0.0
        self._day_low = float("inf")
        self._closes.clear()
        self._ema20.clear()
        self._daily_entries.clear()

    def on_data(self, slice: Slice) -> None:
        now = self.time
        date_str = now.strftime("%Y-%m-%d")
        if date_str != self._cur_date:
            # Settle any leftover open trades from prior day
            if self._open_trades and self._last_spot > 0:
                self._settle_all(self._last_spot, now)
            self._reset_day(date_str)

        # Update underlying 1-min bar stats
        bar = slice.bars.get(self.spx_symbol)
        if bar is None:
            return
        spot = float(bar.close)
        self._last_spot = spot
        if self._day_open == 0.0:
            self._day_open = float(bar.open)
        self._day_high = max(self._day_high, float(bar.high))
        self._day_low = min(self._day_low, float(bar.low))
        if len(self._closes) < 30:
            self._or_high = max(self._or_high, float(bar.high))
            self._or_low = min(self._or_low, float(bar.low))
        self._closes.append(spot)
        alpha = 2.0 / (20.0 + 1.0)
        prev_ema = self._ema20[-1] if self._ema20 else spot
        self._ema20.append(alpha * spot + (1.0 - alpha) * prev_ema)

        # 16:00 ET cash settlement
        if now.hour == 16 and now.minute >= 0:
            if self._open_trades:
                self._settle_all(spot, now)
            return

        chain = slice.option_chains.get(self.opt_symbol)
        if chain is None:
            return

        # Index contracts by Symbol for O(1) stop checks
        by_sym = {c.symbol: c for c in chain}

        # 1. Mark & stop-check open trades every minute
        if self._open_trades:
            still_open: list[Trade] = []
            for t in self._open_trades:
                if self._check_stop(t, by_sym, now):
                    self._closed_trades.append(t)
                    self._daily_pnl[t.date] += t.pnl_usd
                else:
                    still_open.append(t)
            self._open_trades = still_open

        # 2. Evaluate new entries between 10:00 and 15:00 ET
        if not ((10, 0) <= (now.hour, now.minute) <= (15, 0)):
            return
        if len(self._closes) < 30:
            return

        triggers = self._evaluate_regime(spot)
        if not triggers:
            return

        puts = [c for c in chain if c.right == OptionRight.PUT and c.bid_price > 0 and c.ask_price >= c.bid_price]
        calls = [c for c in chain if c.right == OptionRight.CALL and c.bid_price > 0 and c.ask_price >= c.bid_price]

        move_pct = (spot - self._day_open) / self._day_open * 100.0
        for strat in triggers:
            prev_times = self._daily_entries[strat]
            if len(prev_times) >= self.MAX_ENTRIES_PER_STRATEGY_PER_DAY:
                continue
            if prev_times and (now - prev_times[-1]).total_seconds() < self.COOLDOWN_MINUTES * 60:
                continue

            kind, stop_mult = self._strategy_spec(strat, move_pct)
            trade = self._open_trade(strat, kind, stop_mult, spot, puts, calls, now, date_str)
            if trade is not None:
                self._open_trades.append(trade)
                self._daily_entries[strat].append(now)

        # Track peak concurrent margin
        cur_margin = sum(t.max_loss_usd for t in self._open_trades)
        if cur_margin > self._peak_margin_usd:
            self._peak_margin_usd = cur_margin

    # --- Regime & Strike Helpers ---

    def _evaluate_regime(self, spot: float) -> list[str]:
        ema = self._ema20[-1]
        ema_prev = self._ema20[max(0, len(self._ema20) - 6)]
        ema_slope = ema - ema_prev

        move_pct = (spot - self._day_open) / self._day_open * 100.0
        range_pct = (self._day_high - self._day_low) / self._day_open * 100.0

        n = len(self._closes)
        mean = sum(self._closes) / n
        var = sum((x - mean) ** 2 for x in self._closes) / n
        std = math.sqrt(var)
        z = (spot - mean) / std if std > 1e-9 else 0.0

        out: list[str] = []
        if spot > self._or_high and spot > ema and ema_slope > 0:
            out.append("trend_put")
        if spot < self._or_low and spot < ema and ema_slope < 0:
            out.append("trend_call")
        if self._or_low <= spot <= self._or_high and range_pct <= 0.80 and abs(z) <= 1.2:
            out.append("range_condor")

        last3 = self._closes[-3:]
        if abs(move_pct) >= 0.65 or abs(z) >= 2.0:
            if move_pct > 0 and last3[-1] <= max(last3[:-1]):
                out.append("reversal_fade")
            elif move_pct < 0 and last3[-1] >= min(last3[:-1]):
                out.append("reversal_fade")
        return out

    @staticmethod
    def _strategy_spec(strat: str, move_pct: float) -> tuple[str, float | None]:
        if strat == "trend_put":
            return "put_spread", 1.5
        if strat == "trend_call":
            return "call_spread", 1.5
        if strat == "range_condor":
            return "iron_condor", 1.0
        kind = "call_spread" if move_pct >= 0 else "put_spread"
        return kind, None

    def _pick_short(self, contracts: list[Any]) -> Any | None:
        in_band = [
            c
            for c in contracts
            if c.greeks is not None
            and c.greeks.delta is not None
            and self.MIN_DELTA <= abs(float(c.greeks.delta)) <= self.MAX_DELTA
        ]
        if not in_band:
            return None
        return min(in_band, key=lambda c: abs(abs(float(c.greeks.delta)) - self.TARGET_DELTA))

    def _pick_wing(self, contracts: list[Any], short_strike: float, is_put: bool) -> Any | None:
        target = short_strike - self.WING_WIDTH if is_put else short_strike + self.WING_WIDTH
        pool = [
            c
            for c in contracts
            if c.ask_price > 0 and ((is_put and c.strike < short_strike) or (not is_put and c.strike > short_strike))
        ]
        if not pool:
            return None
        return min(pool, key=lambda c: abs(float(c.strike) - target))

    def _open_trade(
        self,
        strat: str,
        kind: str,
        stop_mult: float | None,
        spot: float,
        puts: list[Any],
        calls: list[Any],
        now: dt.datetime,
        date_str: str,
    ) -> Trade | None:
        legs: dict[str, tuple[Any, float]] = {}
        credit = 0.0
        widths: list[float] = []

        if kind in ("put_spread", "iron_condor"):
            sp = self._pick_short(puts)
            if sp is None:
                return None
            lp = self._pick_wing(puts, float(sp.strike), is_put=True)
            if lp is None:
                return None
            legs["short_put"] = (sp.symbol, float(sp.strike))
            legs["long_put"] = (lp.symbol, float(lp.strike))
            credit += float(sp.bid_price) - float(lp.ask_price)
            widths.append(abs(float(sp.strike) - float(lp.strike)))

        if kind in ("call_spread", "iron_condor"):
            sc = self._pick_short(calls)
            if sc is None:
                return None
            lc = self._pick_wing(calls, float(sc.strike), is_put=False)
            if lc is None:
                return None
            legs["short_call"] = (sc.symbol, float(sc.strike))
            legs["long_call"] = (lc.symbol, float(lc.strike))
            credit += float(sc.bid_price) - float(lc.ask_price)
            widths.append(abs(float(lc.strike) - float(sc.strike)))

        if credit <= 0.10 or not widths:
            return None

        width = max(widths)
        num_legs = len(legs)
        entry_comm = num_legs * self.COMMISSION_PER_LEG
        max_loss = max(width - credit, 0.0) * self.CONTRACT_MULT + entry_comm

        tid = self._next_id
        self._next_id += 1
        return Trade(
            trade_id=tid,
            date=date_str,
            strategy=strat,
            kind=kind,
            opened_at=now.strftime("%H:%M"),
            entry_spot=spot,
            width=width,
            num_legs=num_legs,
            entry_credit=round(credit, 4),
            entry_comm=entry_comm,
            stop_mult=stop_mult,
            max_loss_usd=round(max_loss, 2),
            legs=legs,
        )

    def _check_stop(self, t: Trade, by_sym: dict[Any, Any], now: dt.datetime) -> bool:
        debit = 0.0
        for s_role, l_role in (("short_put", "long_put"), ("short_call", "long_call")):
            if s_role in t.legs and l_role in t.legs:
                sc = by_sym.get(t.legs[s_role][0])
                lc = by_sym.get(t.legs[l_role][0])
                if sc is None or lc is None:
                    return False
                # Buy back short at ask, sell long at bid
                debit += float(sc.ask_price) - float(lc.bid_price)
        debit = max(0.0, debit)
        if debit > t.mae_debit:
            t.mae_debit = debit

        if t.stop_mult is None:
            return False
        stop_trigger = t.entry_credit * (1.0 + t.stop_mult)
        if debit >= stop_trigger:
            fill_debit = debit + self.STOP_SLIPPAGE_SHOCK
            t.status = "stopped"
            t.closed_at = now.strftime("%H:%M")
            t.close_debit = round(fill_debit, 4)
            t.close_comm = t.num_legs * self.COMMISSION_PER_LEG
            t.pnl_usd = round((t.entry_credit - fill_debit) * self.CONTRACT_MULT - t.entry_comm - t.close_comm, 2)
            return True
        return False

    def _settle_all(self, close_spot: float, now: dt.datetime) -> None:
        for t in self._open_trades:
            intrinsic = 0.0
            if "short_put" in t.legs and "long_put" in t.legs:
                sp_k = t.legs["short_put"][1]
                lp_k = t.legs["long_put"][1]
                intrinsic += max(0.0, sp_k - close_spot) - max(0.0, lp_k - close_spot)
            if "short_call" in t.legs and "long_call" in t.legs:
                sc_k = t.legs["short_call"][1]
                lc_k = t.legs["long_call"][1]
                intrinsic += max(0.0, close_spot - sc_k) - max(0.0, close_spot - lc_k)
            t.status = "expired"
            t.closed_at = now.strftime("%H:%M")
            t.close_debit = round(intrinsic, 4)
            t.close_comm = 0.0
            t.pnl_usd = round((t.entry_credit - intrinsic) * self.CONTRACT_MULT - t.entry_comm, 2)
            self._closed_trades.append(t)
            self._daily_pnl[t.date] += t.pnl_usd
        self._open_trades.clear()

    # --- Final Audit Report ---

    def _stats_block(self, label: str, trades: list[Trade]) -> str:
        if not trades:
            return f"{label}: 0 trades"
        pnls = [t.pnl_usd for t in trades]
        total = sum(pnls)
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]
        wr = 100.0 * len(wins) / len(pnls)
        gross_win = sum(wins)
        gross_loss = abs(sum(losses))
        pf = gross_win / gross_loss if gross_loss > 0 else float("inf")

        # Daily equity curve & Sharpe / Max DD
        by_day: dict[str, float] = defaultdict(float)
        for t in trades:
            by_day[t.date] += t.pnl_usd
        day_vals = [by_day[d] for d in sorted(by_day)]
        eq = 0.0
        peak = 0.0
        max_dd = 0.0
        for v in day_vals:
            eq += v
            peak = max(peak, eq)
            max_dd = max(max_dd, peak - eq)

        mean_d = sum(day_vals) / len(day_vals)
        sd_d = math.sqrt(sum((v - mean_d) ** 2 for v in day_vals) / max(1, len(day_vals) - 1))
        sharpe = (mean_d / sd_d * math.sqrt(252.0)) if sd_d > 0 else 0.0
        stopped = sum(1 for t in trades if t.status == "stopped")

        return (
            f"{label:<16} n={len(trades):<5} days={len(day_vals):<4} "
            f"PnL=${total:+10,.2f} WR={wr:5.1f}% PF={pf:4.2f} "
            f"Sharpe={sharpe:5.2f} MaxDD=${max_dd:9,.2f} stops={stopped}"
        )

    def on_end_of_algorithm(self) -> None:
        if self._open_trades and self._last_spot > 0:
            self._settle_all(self._last_spot, self.time)

        lines = [
            "=== SPXW 0DTE 4-STRATEGY BACKTEST AUDIT ===",
            f"Config: wing={self.WING_WIDTH:g}pt | comm=${self.COMMISSION_PER_LEG:.2f}/leg | "
            f"stop_slippage_shock=${self.STOP_SLIPPAGE_SHOCK:.2f}/sh | peak_margin=${self._peak_margin_usd:,.0f}",
            self._stats_block("ALL", self._closed_trades),
            self._stats_block(
                "IN-SAMPLE",
                [t for t in self._closed_trades if t.date < self.OOS_SPLIT_DATE],
            ),
            self._stats_block(
                "OUT-OF-SAMPLE",
                [t for t in self._closed_trades if t.date >= self.OOS_SPLIT_DATE],
            ),
            "--- By Strategy ---",
        ]
        for s in ("trend_put", "trend_call", "range_condor", "reversal_fade"):
            lines.append(self._stats_block(s, [t for t in self._closed_trades if t.strategy == s]))

        if self._peak_margin_usd > 0:
            total_pnl = sum(t.pnl_usd for t in self._closed_trades)
            ret_margin = 100.0 * total_pnl / self._peak_margin_usd
            lines.append(f"Total Return on Peak Concurrent Margin (${self._peak_margin_usd:,.0f}): {ret_margin:+.1f}%")

        worst_days = sorted(self._daily_pnl.items(), key=lambda kv: kv[1])[:5]
        lines.append("--- Worst 5 Days ---")
        for d, pnl in worst_days:
            lines.append(f"  {d}: ${pnl:+,.2f}")

        for line in lines:
            self.log(line)
