"""Importing this package registers every strategy module in it."""

from trader.strategies import (  # noqa: F401
    gap_fade,
    noise_breakout,
    orb,
    rsi2_pullback,
    sma_cross,
    vwap_reversion,
)
