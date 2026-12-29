"""Compare every strategy across symbols and commit to a verdict on each pair."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import pandas as pd

from trader.backtest import BacktestResult, run_backtest, split_locked, walk_forward, walk_forward_locked
from trader.bars import BarsError
from trader.cef import ALL_CEF_UNIVERSE, CEF_UNIVERSE, MUNI_CEF_UNIVERSE
from trader.data import load_bars
from trader.sizing import DEFAULT_RISK_PER_TRADE, position_fraction
from trader.strategy import REGISTRY, target_positions
from trader.verdict import Verdict, correlated_pairs, judge, judge_pooled

ROW = "{:<16}{:<6}{:>8}{:>8}{:>8}{:>7}{:>7}{:>7}{:>8}{:>8}  {}"

UNIVERSES: dict[str, tuple[str, ...]] = {
    "core": ("SPY", "QQQ", "IWM", "DIA", "TLT", "IEF", "GLD", "XLK", "XLF", "XLE", "XLV", "XLI", "XLU", "SMH"),
    "mega": ("AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "AVGO", "AMD", "COST", "ORCL", "NFLX", "JPM", "XOM", "UNH"),
    "sectors": (
        "XLK", "XLF", "XLE", "XLV", "XLI", "XLU", "XLY", "XLP", "XLB", "XLRE", "XLC",
        "SMH", "XBI", "KRE", "XHB", "ITB", "ARKK",
    ),
    "macro": ("TLT", "IEF", "SHY", "HYG", "LQD", "GLD", "SLV", "USO", "UNG", "UUP", "EEM", "EFA", "FXI", "EWJ"),
    "highbeta": (
        "TSLA", "NVDA", "AMD", "PLTR", "COIN", "MSTR", "CRWD", "SNOW",
        "SHOP", "UBER", "APP", "HOOD", "SOFI", "RIVN", "ARM", "SMCI",
    ),
    "midcap": (
        "CELH", "DUOL", "TOST", "CAVA", "ONON", "ELF", "DKNG", "RBLX",
        "NET", "DDOG", "MDB", "TTD", "AXON", "DECK", "LULU", "HIMS",
    ),
    "cef": CEF_UNIVERSE,
    "muni_cef": MUNI_CEF_UNIVERSE,
    "all_cef": ALL_CEF_UNIVERSE,
    "bdc": (
        "ARCC", "MAIN", "HTGC", "OBDC", "FSK", "GBDC", "BXSL", "TRIN",
        "CSWC", "GLAD", "GAIN", "FDUS", "CGBD", "TSLX", "MFIC", "NMFC",
    ),
    "smallcap": (
        "BKE", "BOOT", "CALM", "CWH", "CVCO", "DXPE", "ENSG", "GFF", "HZO", "INSW",
        "KTB", "MHO", "NMIH", "PATK", "PLAB", "PRDO", "SHOO", "SNEX", "TPH", "UFPI",
    ),
    "small_etf": (
        "CSD", "MNA", "BDRY", "WOOD", "PFF", "PGX", "CWB", "ICVT",
        "URNM", "COPX", "SILJ", "KWEB", "EWZ", "EWW", "AVUV", "IJS",
    ),
}
UNIVERSES["uninvestable"] = tuple(
    dict.fromkeys(
        ALL_CEF_UNIVERSE
        + UNIVERSES["bdc"]
        + UNIVERSES["smallcap"]
        + UNIVERSES["small_etf"]
    )
)
UNIVERSES["all"] = UNIVERSES["core"] + UNIVERSES["mega"]
UNIVERSES["expanded"] = tuple(
    dict.fromkeys(
        UNIVERSES["core"]
        + UNIVERSES["mega"]
        + UNIVERSES["sectors"]
        + UNIVERSES["macro"]
        + UNIVERSES["highbeta"]
        + UNIVERSES["midcap"]
    )
)


def resolve_symbols(spec: str) -> list[str]:
    """Expand comma-separated symbols and @universe presets (e.g. '@core', '@mega', '@all')."""
    out: list[str] = []
    for token in (t.strip() for t in spec.split(",") if t.strip()):
        if token.startswith("@"):
            name = token[1:].lower()
            if name not in UNIVERSES:
                raise ValueError(f"unknown universe {token!r}; choose from {', '.join('@' + k for k in sorted(UNIVERSES))}")
            for sym in UNIVERSES[name]:
                if sym not in out:
                    out.append(sym)
        else:
            sym = token.upper()
            if sym not in out:
                out.append(sym)
    return out


@dataclass(frozen=True)
class Comparison:
    strategy: str
    symbol: str
    in_sample: BacktestResult
    holdout: BacktestResult
    verdict: Verdict

    @property
    def label(self) -> str:
        return f"{self.strategy}/{self.symbol}"


def avg_dollar_volume(bars: pd.DataFrame, window: int = 20) -> float:
    """Mean daily dollar volume (Close * Volume) over the trailing `window` trading sessions."""
    if bars.empty:
        return 0.0
    daily_dv = (bars["Close"] * bars["Volume"]).groupby(bars.index.date).sum()
    if daily_dv.empty:
        return 0.0
    return float(daily_dv.iloc[-window:].mean())


def _adv_in_bounds(
    bars: pd.DataFrame,
    min_adv_usd: float | None,
    max_adv_usd: float | None,
) -> bool:
    if min_adv_usd is None and max_adv_usd is None:
        return True
    adv = avg_dollar_volume(bars)
    if min_adv_usd is not None and adv < min_adv_usd:
        return False
    if max_adv_usd is not None and adv > max_adv_usd:
        return False
    return True


def run_comparison(
    symbols: list[str],
    days: int,
    source: str,
    split: float,
    cost_bps: float,
    only_strategies: set[str] | None = None,
    feed: str = "auto",
    holdout_start: str | None = None,
    min_adv_usd: float | None = None,
    max_adv_usd: float | None = None,
) -> list[Comparison]:
    bars: dict[tuple[str, str, str], pd.DataFrame | None] = {}
    rows = []
    for spec in REGISTRY.values():
        if spec.signed:  # pair strategies need two symbols; see `trader pair`
            continue
        if only_strategies is not None and spec.name not in only_strategies:
            continue
        for symbol in symbols:
            key = (symbol, spec.timeframe, spec.session)
            if key not in bars:
                try:
                    bars[key] = load_bars(symbol, spec.timeframe, days, source, session=spec.session, feed=feed)
                except BarsError:
                    bars[key] = None
            frame = bars[key]
            if frame is None or not _adv_in_bounds(frame, min_adv_usd, max_adv_usd):
                continue
            if holdout_start:
                try:
                    in_sample, holdout = walk_forward_locked(spec, frame, holdout_start, cost_bps=cost_bps)
                except ValueError:
                    continue
            else:
                in_sample, holdout = walk_forward(spec, frame, split, cost_bps=cost_bps)
            rows.append(Comparison(spec.name, symbol, in_sample, holdout, judge(in_sample, holdout)))
    return sorted(rows, key=lambda row: row.holdout.return_pct, reverse=True)


def pool_overfit_audit(
    daily_returns_by_symbol: dict[str, pd.Series],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
):
    """Run CSCV PBO and Hansen SPA / White RC on a multi-symbol strategy return map.

    Returns (CSCVResult, SPAResult) or None if fewer than 2 variants or 40 aligned days exist.
    """
    from trader.verifier import VerifierError, cscv_pbo, hansen_spa_test

    if len(daily_returns_by_symbol) < 2:
        return None
    norm: dict[str, pd.Series] = {}
    for sym, ser in daily_returns_by_symbol.items():
        if ser is None or len(ser) == 0:
            continue
        tmp = ser.copy()
        tmp.index = pd.to_datetime(tmp.index.date)
        tmp = tmp[~tmp.index.duplicated(keep="last")]
        norm[sym] = tmp
    if len(norm) < 2:
        return None
    mat = pd.DataFrame(norm).sort_index().fillna(0.0)
    if len(mat) < 40:
        return None
    try:
        cscv = cscv_pbo(mat)
        spa = hansen_spa_test(mat, n_bootstrap=n_bootstrap, seed=seed)
    except VerifierError:
        return None
    return cscv, spa


def print_comparison(rows: list[Comparison], risk_per_trade: float = DEFAULT_RISK_PER_TRADE) -> None:
    print(ROW.format("strategy", "sym", "IS ret%", "HO ret%", "HO b&h%", "trades", "win%", "payoff", "exp%/tr", "PF", "verdict"))
    for row in rows:
        out = row.holdout
        why = "PAPER" if row.verdict.label == "paper" else "pass: " + row.verdict.reasons[0]
        print(
            ROW.format(
                row.strategy, row.symbol, f"{row.in_sample.return_pct:.1f}", f"{out.return_pct:.1f}",
                f"{out.buy_hold_pct:.1f}", out.trades, f"{out.win_rate_pct:.0f}", f"{out.payoff_ratio:.2f}",
                f"{out.expectancy_pct:.3f}", f"{out.profit_factor:.2f}", why,
            )
        )

    candidates = [row for row in rows if row.verdict.label == "paper"]
    print(f"\n{len(candidates)} of {len(rows)} pairs cleared every gate.")

    # Pooled cross-symbol verdicts (essential for low-frequency event/calendar strategies)
    by_strategy: dict[str, list[Comparison]] = defaultdict(list)
    for row in rows:
        by_strategy[row.strategy].append(row)
    multi = {name: items for name, items in by_strategy.items() if len(items) >= 2}
    if multi:
        print("\nPooled basket verdicts (cross-symbol trade counts):")
        for name, items in sorted(multi.items()):
            pooled = judge_pooled([(c.in_sample, c.holdout) for c in items])
            total_tr = sum(c.holdout.trades for c in items)
            distinct_dates = len({d for c in items for d in c.holdout.entry_dates})
            dates_str = f" dates={distinct_dates:<3}" if distinct_dates else ""
            prof = sum(1 for c in items if c.holdout.return_pct > 0)
            mean_ho = sum(c.holdout.return_pct for c in items) / len(items)
            why = "POOLED PAPER" if pooled.label == "paper" else "pass: " + pooled.reasons[0]
            audit = pool_overfit_audit({c.symbol: c.in_sample.daily_returns for c in items})
            audit_str = ""
            if audit is not None:
                cscv, spa = audit
                audit_str = f" | PBO={cscv.pbo * 100:.1f}% SPA={spa.spa_beats_luck_pct:.1f}% (RC {spa.rc_beats_luck_pct:.1f}%)"
            print(f"  {name:<18} syms={len(items):<3} prof={prof}/{len(items):<3} trades={total_tr:<4}{dates_str} meanHO={mean_ho:+6.2f}%  {why}{audit_str}")

    if not candidates:
        print("No single-symbol pair cleared every gate.")
        return

    print(f"\nSizing at {risk_per_trade:.1%} of equity risked per trade (smaller of half-Kelly and worst-trade limit):")
    size_row = "{:<24}{:>10}{:>14}{:>14}{:>12}"
    print(size_row.format("candidate", "size", "worst trade%", "worst day%", "HO maxDD%"))
    for row in candidates:
        out = row.holdout
        print(
            size_row.format(
                row.label, f"{position_fraction(out, risk_per_trade):.0%}", f"{out.worst_trade_pct:.2f}",
                f"{out.worst_day_pct:.2f}", f"{out.max_drawdown_pct:.2f}",
            )
        )

    pairs = correlated_pairs({row.label: row.holdout.daily_returns for row in candidates})
    if pairs:
        print("\nSame bet (daily returns correlated). Run one, or split size between them:")
        for first, second, correlation in pairs:
            print(f"  {first}  ~  {second}   corr {correlation:.2f}")


@dataclass(frozen=True)
class DevComparison:
    strategy: str
    symbol: str
    dev: BacktestResult
    folds_positive: int
    folds_total: int

    @property
    def label(self) -> str:
        return f"{self.strategy}/{self.symbol}"


def run_comparison_dev_only(
    symbols: list[str],
    days: int,
    source: str,
    holdout_start: str,
    cost_bps: float,
    only_strategies: set[str] | None = None,
    feed: str = "auto",
    folds: int = 5,
    min_adv_usd: float | None = None,
    max_adv_usd: float | None = None,
) -> list[DevComparison]:
    """Evaluate strategies ONLY on dev bars strictly before `holdout_start` (holdout blind)."""
    from trader.verifier import fold_sharpes

    bars: dict[tuple[str, str, str], pd.DataFrame | None] = {}
    rows: list[DevComparison] = []
    for spec in REGISTRY.values():
        if spec.signed:
            continue
        if only_strategies is not None and spec.name not in only_strategies:
            continue
        for symbol in symbols:
            key = (symbol, spec.timeframe, spec.session)
            if key not in bars:
                try:
                    bars[key] = load_bars(symbol, spec.timeframe, days, source, session=spec.session, feed=feed)
                except BarsError:
                    bars[key] = None
            frame = bars[key]
            if frame is None or not _adv_in_bounds(frame, min_adv_usd, max_adv_usd):
                continue
            try:
                dev_bars, _ = split_locked(frame, holdout_start)
            except ValueError:
                continue
            dev_target = target_positions(spec, frame).loc[dev_bars.index]
            dev_res = run_backtest(spec, dev_bars, cost_bps=cost_bps, target=dev_target)
            f_srs = fold_sharpes(dev_res.daily_returns, k=folds)
            rows.append(
                DevComparison(
                    strategy=spec.name,
                    symbol=symbol,
                    dev=dev_res,
                    folds_positive=sum(1 for s in f_srs if s > 0),
                    folds_total=len(f_srs),
                )
            )
    return sorted(rows, key=lambda row: row.dev.sharpe, reverse=True)


def print_dev_comparison(rows: list[DevComparison], holdout_start: str) -> None:
    hdr = "{:<18}{:<7}{:>9}{:>9}{:>8}{:>9}{:>8}{:>7}{:>8}"
    print(f"DEV-ONLY screen (holdout >= {holdout_start} locked & untouched)")
    print(hdr.format("strategy", "sym", "dev ret%", "dev b&h%", "Sharpe", "maxDD%", "trades", "PF", "folds+"))
    for row in rows:
        d = row.dev
        print(
            hdr.format(
                row.strategy,
                row.symbol,
                f"{d.return_pct:.1f}",
                f"{d.buy_hold_pct:.1f}",
                f"{d.sharpe:.2f}",
                f"{d.max_drawdown_pct:.1f}",
                d.trades,
                f"{d.profit_factor:.2f}",
                f"{row.folds_positive}/{row.folds_total}",
            )
        )
    print(f"\n{len(rows)} pair(s) evaluated on dev only. Run `trader verify` on top candidate(s).")
    by_strategy: dict[str, list[DevComparison]] = defaultdict(list)
    for row in rows:
        by_strategy[row.strategy].append(row)
    multi = {name: items for name, items in by_strategy.items() if len(items) >= 2}
    if multi:
        print("\nPool overfit audit (dev only):")
        for name, items in sorted(multi.items()):
            audit = pool_overfit_audit({c.symbol: c.dev.daily_returns for c in items})
            if audit is None:
                continue
            cscv, spa = audit
            flag = "PASS" if cscv.pbo < 0.05 else ("MARGINAL" if cscv.pbo <= 0.15 else "REJECT")
            print(
                f"  {name:<18} syms={len(items):<3} PBO={cscv.pbo * 100:.1f}% [{flag}]  "
                f"SPA={spa.spa_beats_luck_pct:.1f}% (RC {spa.rc_beats_luck_pct:.1f}%, best={spa.best_variant})"
            )
