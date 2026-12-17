"""QuantConnect LEAN Python algorithm: 30-DTE Regime-Filtered ETF Vol Sleeve (IWM, TLT, GLD).

Paste this entire file into a new QuantConnect Python project (`main.py`) and click Backtest.

Why this avoids the 0DTE SPX trap:
  - 30 DTE (exit at 14 DTE or 50% TP): eliminates final-week gamma-gap risk.
  - 3 uncorrelated macro/niche ETFs (IWM small-cap, TLT bonds, GLD gold): penny-wide spreads,
    not crowded SPX 0DTE.
  - Structural VRP filter: only sell when 20d Realized Vol < Short-Strike Implied Vol
    AND VIX < VIX3M (contango — skips crash/backwardation regimes).
  - Defined risk: 5-pt wings (~$500 max risk/spread), max 1 open position per ETF.
  - Honest fills: natural bid/ask + $0.65/leg commission + configurable exit slippage shock.
"""

from __future__ import annotations

import datetime as dt
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from AlgorithmImports import *  # noqa: F401, F403


@dataclass
class SpreadTrade:
    trade_id: int
    symbol: str
    opened_date: str
    expiry: dt.date
    entry_spot: float
    width: float
    num_legs: int
    entry_credit: float  # $/share natural credit (short bid - long ask)
    entry_comm: float
    max_loss_usd: float
    legs: dict[str, tuple[Any, float]] = field(default_factory=dict)
    status: str = "open"  # open | tp | dte_exit | stop | expired
    closed_date: str = ""
    close_debit: float = 0.0
    close_comm: float = 0.0
    pnl_usd: float = 0.0


class EtfVrp30Dte(QCAlgorithm):
    # --- Configurable Parameters ---
    START_DATE = (2020, 1, 2)
    END_DATE = (2026, 4, 30)
    OOS_SPLIT_DATE = "2024-01-01"

    TICKERS = ("IWM", "TLT", "GLD")
    STRUCTURE = "iron_condor"  # "iron_condor" or "put_spread"
    TARGET_DTE = 30
    MIN_DTE = 21
    MAX_DTE = 45
    EXIT_DTE = 14  # close before final 2 weeks of gamma risk

    TARGET_DELTA = 0.16
    MIN_DELTA = 0.10
    MAX_DELTA = 0.24
    WING_WIDTH = 5.0  # $5 wide wings (~$500 max risk per contract)

    TP_FRACTION = 0.50  # take profit at 50% of entry credit
    STOP_MULT = 2.00  # stop if loss >= 200% of credit (debit >= 3.0x credit)

    COMMISSION_PER_LEG = 0.65
    CONTRACT_MULT = 100.0
    EXIT_SLIPPAGE_SHOCK = 0.05  # $/share extra adverse fill on exits (stress test at 0.15)
    USE_VIX_CONTANGO_FILTER = True
    USE_RV_LT_IV_FILTER = True

    def initialize(self) -> None:
        self.set_start_date(*self.START_DATE)
        self.set_end_date(*self.END_DATE)
        self.set_cash(50_000)

        self._eq_syms: dict[str, Any] = {}
        self._opt_syms: dict[str, Any] = {}
        self._closes: dict[str, list[float]] = {t: [] for t in self.TICKERS}

        for t in self.TICKERS:
            eq = self.add_equity(t, Resolution.HOUR)
            eq.set_data_normalization_mode(DataNormalizationMode.RAW)
            self._eq_syms[t] = eq.symbol

            opt = self.add_option(t, Resolution.HOUR)
            opt.set_filter(lambda u: u.include_weeklys().expiration(self.MIN_DTE, self.MAX_DTE).strikes(-15, 15))
            opt.price_model = OptionPriceModels.black_scholes()
            self._opt_syms[t] = opt.symbol

        # CBOE VIX & VIX3M for term-structure regime filter
        self._vix = self.add_data(CBOE, "VIX", Resolution.DAILY).symbol
        self._vix3m = self.add_data(CBOE, "VIX3M", Resolution.DAILY).symbol
        self._last_vix: float | None = None
        self._last_vix3m: float | None = None

        self._next_id = 1
        self._open_trades: dict[str, SpreadTrade] = {}  # ticker -> active trade (max 1 per ETF)
        self._closed_trades: list[SpreadTrade] = []
        self._daily_pnl: dict[str, float] = defaultdict(float)
        self._peak_margin_usd: float = 0.0
        self._last_checked_day: str = ""
        self._skips_vix = 0
        self._skips_vrp = 0

    def on_data(self, slice: Slice) -> None:
        if slice.contains_key(self._vix) and slice[self._vix] is not None:
            self._last_vix = float(slice[self._vix].close)
        if slice.contains_key(self._vix3m) and slice[self._vix3m] is not None:
            self._last_vix3m = float(slice[self._vix3m].close)

        now = self.time
        # Evaluate once per trading day at 15:00 ET (avoids open/close noise, runs fast)
        if now.hour != 15:
            return
        day_str = now.strftime("%Y-%m-%d")
        if day_str == self._last_checked_day:
            return
        self._last_checked_day = day_str

        # Record daily closes for 20-day realized vol
        spots: dict[str, float] = {}
        for t, sym in self._eq_syms.items():
            bar = slice.bars.get(sym)
            if bar is not None and float(bar.close) > 0:
                px = float(bar.close)
                spots[t] = px
                self._closes[t].append(px)
                if len(self._closes[t]) > 30:
                    self._closes[t] = self._closes[t][-30:]

        # 1. Manage open positions (TP, DTE exit, or Stop)
        for t in list(self._open_trades.keys()):
            trade = self._open_trades[t]
            chain = slice.option_chains.get(self._opt_syms[t])
            spot = spots.get(t)
            if self._manage_open(trade, chain, spot, now, day_str):
                self._closed_trades.append(trade)
                self._daily_pnl[day_str] += trade.pnl_usd
                del self._open_trades[t]

        # 2. Check VIX term-structure contango before opening new positions
        vix_ok = True
        if self.USE_VIX_CONTANGO_FILTER and self._last_vix is not None and self._last_vix3m is not None:
            vix_ok = self._last_vix < self._last_vix3m
            if not vix_ok:
                self._skips_vix += 1

        # 3. Open new 30-DTE spreads on any ETF without an active position
        if vix_ok:
            for t in self.TICKERS:
                if t in self._open_trades or t not in spots:
                    continue
                rv = self._realized_vol_20d(t)
                if rv is None:
                    continue
                chain = slice.option_chains.get(self._opt_syms[t])
                if chain is None:
                    continue
                trade = self._try_open(t, spots[t], rv, chain, now, day_str)
                if trade is not None:
                    self._open_trades[t] = trade

        cur_margin = sum(tr.max_loss_usd for tr in self._open_trades.values())
        if cur_margin > self._peak_margin_usd:
            self._peak_margin_usd = cur_margin

    # --- Helpers ---

    def _realized_vol_20d(self, ticker: str) -> float | None:
        closes = self._closes[ticker]
        if len(closes) < 21:
            return None
        rets = [math.log(closes[i] / closes[i - 1]) for i in range(len(closes) - 20, len(closes))]
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / max(1, len(rets) - 1)
        return math.sqrt(var * 252.0)

    def _pick_short(self, contracts: list[Any]) -> Any | None:
        pool = [
            c
            for c in contracts
            if c.bid_price > 0.05
            and c.ask_price >= c.bid_price
            and c.greeks is not None
            and c.greeks.delta is not None
            and self.MIN_DELTA <= abs(float(c.greeks.delta)) <= self.MAX_DELTA
        ]
        if not pool:
            return None
        return min(pool, key=lambda c: abs(abs(float(c.greeks.delta)) - self.TARGET_DELTA))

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

    def _try_open(
        self,
        ticker: str,
        spot: float,
        rv: float,
        chain: Any,
        now: dt.datetime,
        day_str: str,
    ) -> SpreadTrade | None:
        # Pick expiry closest to TARGET_DTE
        expiries = sorted({c.expiry.date() for c in chain})
        valid_exps = [e for e in expiries if self.MIN_DTE <= (e - now.date()).days <= self.MAX_DTE]
        if not valid_exps:
            return None
        exp = min(valid_exps, key=lambda e: abs((e - now.date()).days - self.TARGET_DTE))

        puts = [c for c in chain if c.expiry.date() == exp and c.right == OptionRight.PUT]
        calls = [c for c in chain if c.expiry.date() == exp and c.right == OptionRight.CALL]

        sp = self._pick_short(puts)
        if sp is None:
            return None
        lp = self._pick_wing(puts, float(sp.strike), is_put=True)
        if lp is None:
            return None

        legs: dict[str, tuple[Any, float]] = {
            "short_put": (sp.symbol, float(sp.strike)),
            "long_put": (lp.symbol, float(lp.strike)),
        }
        credit = float(sp.bid_price) - float(lp.ask_price)
        widths = [abs(float(sp.strike) - float(lp.strike))]
        ivs = [float(sp.implied_volatility)] if sp.implied_volatility > 0 else []

        if self.STRUCTURE == "iron_condor":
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
            if sc.implied_volatility > 0:
                ivs.append(float(sc.implied_volatility))

        if self.USE_RV_LT_IV_FILTER and ivs:
            avg_iv = sum(ivs) / len(ivs)
            if rv >= avg_iv:
                self._skips_vrp += 1
                return None

        if credit <= 0.15:
            return None

        width = max(widths)
        num_legs = len(legs)
        entry_comm = num_legs * self.COMMISSION_PER_LEG
        max_loss = max(width - credit, 0.0) * self.CONTRACT_MULT + entry_comm

        tid = self._next_id
        self._next_id += 1
        return SpreadTrade(
            trade_id=tid,
            symbol=ticker,
            opened_date=day_str,
            expiry=exp,
            entry_spot=spot,
            width=width,
            num_legs=num_legs,
            entry_credit=round(credit, 4),
            entry_comm=entry_comm,
            max_loss_usd=round(max_loss, 2),
            legs=legs,
        )

    def _manage_open(
        self,
        tr: SpreadTrade,
        chain: Any | None,
        spot: float | None,
        now: dt.datetime,
        day_str: str,
    ) -> bool:
        dte = (tr.expiry - now.date()).days

        # Fallback cash settlement if somehow past expiry
        if dte <= 0 and spot is not None:
            intrinsic = 0.0
            if "short_put" in tr.legs and "long_put" in tr.legs:
                intrinsic += max(0.0, tr.legs["short_put"][1] - spot) - max(0.0, tr.legs["long_put"][1] - spot)
            if "short_call" in tr.legs and "long_call" in tr.legs:
                intrinsic += max(0.0, spot - tr.legs["short_call"][1]) - max(0.0, spot - tr.legs["long_call"][1])
            tr.status = "expired"
            tr.closed_date = day_str
            tr.close_debit = round(intrinsic, 4)
            tr.pnl_usd = round((tr.entry_credit - intrinsic) * self.CONTRACT_MULT - tr.entry_comm, 2)
            return True

        if chain is None:
            return False
        by_sym = {c.symbol: c for c in chain}
        debit = 0.0
        for s_role, l_role in (("short_put", "long_put"), ("short_call", "long_call")):
            if s_role in tr.legs and l_role in tr.legs:
                sc = by_sym.get(tr.legs[s_role][0])
                lc = by_sym.get(tr.legs[l_role][0])
                if sc is None or lc is None:
                    return False
                debit += float(sc.ask_price) - float(lc.bid_price)
        debit = max(0.0, debit)

        tp_debit = tr.entry_credit * (1.0 - self.TP_FRACTION)
        stop_debit = tr.entry_credit * (1.0 + self.STOP_MULT)

        reason = ""
        if debit <= tp_debit:
            reason = "tp"
        elif debit >= stop_debit:
            reason = "stop"
        elif dte <= self.EXIT_DTE:
            reason = "dte_exit"

        if not reason:
            return False

        fill_debit = debit + self.EXIT_SLIPPAGE_SHOCK
        tr.status = reason
        tr.closed_date = day_str
        tr.close_debit = round(fill_debit, 4)
        tr.close_comm = tr.num_legs * self.COMMISSION_PER_LEG
        tr.pnl_usd = round((tr.entry_credit - fill_debit) * self.CONTRACT_MULT - tr.entry_comm - tr.close_comm, 2)
        return True

    # --- Audit Report ---

    def _stats(self, label: str, trades: list[SpreadTrade]) -> str:
        if not trades:
            return f"{label}: 0 trades"
        pnls = [t.pnl_usd for t in trades]
        total = sum(pnls)
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]
        wr = 100.0 * len(wins) / len(pnls)
        pf = sum(wins) / abs(sum(losses)) if losses else float("inf")

        by_day: dict[str, float] = defaultdict(float)
        for t in trades:
            by_day[t.closed_date] += t.pnl_usd
        vals = [by_day[d] for d in sorted(by_day)]
        eq = peak = max_dd = 0.0
        for v in vals:
            eq += v
            peak = max(peak, eq)
            max_dd = max(max_dd, peak - eq)

        mean_d = sum(vals) / len(vals)
        sd_d = math.sqrt(sum((v - mean_d) ** 2 for v in vals) / max(1, len(vals) - 1))
        sharpe = (mean_d / sd_d * math.sqrt(252.0)) if sd_d > 0 else 0.0
        return (
            f"{label:<14} n={len(trades):<4} PnL=${total:+9,.2f} "
            f"WR={wr:5.1f}% PF={pf:4.2f} Sharpe={sharpe:5.2f} MaxDD=${max_dd:8,.2f}"
        )

    def on_end_of_algorithm(self) -> None:
        lines = [
            "=== 30-DTE REGIME-FILTERED ETF VOL AUDIT (IWM / TLT / GLD) ===",
            f"Config: {self.STRUCTURE} | wing=${self.WING_WIDTH:g} | TP={int(self.TP_FRACTION*100)}% | "
            f"exit_DTE={self.EXIT_DTE} | stop={int(self.STOP_MULT*100)}% | slip=${self.EXIT_SLIPPAGE_SHOCK:.2f}/sh | "
            f"peak_margin=${self._peak_margin_usd:,.0f}",
            f"Skips: VIX_backwardation={self._skips_vix} days | RV>=IV={self._skips_vrp} evals",
            self._stats("ALL", self._closed_trades),
            self._stats("IN-SAMPLE", [t for t in self._closed_trades if t.opened_date < self.OOS_SPLIT_DATE]),
            self._stats("OUT-OF-SAMPLE", [t for t in self._closed_trades if t.opened_date >= self.OOS_SPLIT_DATE]),
            "--- By ETF ---",
        ]
        for tk in self.TICKERS:
            lines.append(self._stats(tk, [t for t in self._closed_trades if t.symbol == tk]))
        if self._peak_margin_usd > 0:
            tot = sum(t.pnl_usd for t in self._closed_trades)
            lines.append(f"Total Return on Peak Concurrent Margin (${self._peak_margin_usd:,.0f}): {100.0*tot/self._peak_margin_usd:+.1f}%")
        worst = sorted(self._daily_pnl.items(), key=lambda kv: kv[1])[:5]
        lines.append("--- Worst 5 Days ---")
        for d, p in worst:
            lines.append(f"  {d}: ${p:+,.2f}")
        for line in lines:
            self.log(line)
