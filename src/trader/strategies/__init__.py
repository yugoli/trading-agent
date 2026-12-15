"""Importing this package registers every strategy module in it."""

from trader.strategies import (  # noqa: F401
    calendar_effects,
    cef_discount,
    gap_fade,
    ibs_reversion,
    late_day_gamma,
    macro_ibs_daily,
    nagel_sector_reversal,
    noise_breakout,
    orb,
    orb_pair,
    rsi2_pullback,
    rsi2_swing,
    sma_cross,
    stockbond_corr_trend,
    turn_of_month,
    vwap_reversion,
)
