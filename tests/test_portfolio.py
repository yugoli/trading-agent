"""Tests for multi-sleeve portfolio combiner & diversification audit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trader.portfolio import analyze_portfolio, render_portfolio_audit


def test_uncorrelated_sleeve_improves_sharpe_and_cuts_dd():
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2022-01-03", periods=400)
    a_noise = rng.normal(0.0, 0.01, size=400)
    b_noise = rng.normal(0.0, 0.01, size=400)
    # Center and orthogonalize, then add identical positive drift (+1.0 ann Sharpe each)
    a_noise -= a_noise.mean()
    b_noise -= b_noise.mean()
    b_noise -= a_noise * (np.dot(a_noise, b_noise) / np.dot(a_noise, a_noise))
    a = pd.Series(a_noise + 0.0006, index=idx)
    b = pd.Series(b_noise + 0.0006, index=idx)

    audit = analyze_portfolio({"A": a, "B": b}, {"A": 0.5, "B": 0.5}, benchmark=a)
    assert audit.days == 400
    assert abs(audit.corr_matrix["A"]["B"]) < 0.05
    assert not audit.high_corr_pairs
    assert audit.effective_bets == pytest.approx(2.0, abs=0.05)

    norm_book = next(x for x in audit.books if x.label == "deployed (norm 1x)")
    assert norm_book.sharpe > max(s.sharpe for s in audit.sleeves)
    assert norm_book.ann_vol_pct < min(s.ann_vol_pct for s in audit.sleeves)
    assert all(m.delta_sharpe > 0 for m in audit.marginals)
    rendered = render_portfolio_audit(audit)
    assert "Book Combinations:" in rendered and "Leave-One-Out Marginal" in rendered
    assert "effective bets:" in rendered


def test_duplicate_sleeve_flagged_and_inverse_vol_weights():
    rng = np.random.default_rng(9)
    idx = pd.bdate_range("2022-01-03", periods=250)
    base = pd.Series(rng.normal(0.0004, 0.01, size=250), index=idx)
    double_vol = base * 2.0
    audit = analyze_portfolio({"S1": base, "S2": double_vol}, {"S1": 0.5, "S2": 0.5})
    assert audit.corr_matrix["S1"]["S2"] == pytest.approx(1.0, abs=1e-3)
    assert len(audit.high_corr_pairs) == 1
    assert audit.high_corr_pairs[0][2] == pytest.approx(1.0, abs=1e-3)
    assert audit.effective_bets == pytest.approx(1.0, abs=0.05)
    # Normalized deployed holds 50/50 -> higher vol than S1 alone; inverse-vol lowers vol closer to S1
    ew = next(x for x in audit.books if x.label == "equal-weight (1x)")
    iv = next(x for x in audit.books if x.label == "inverse-vol (1x)")
    assert iv.ann_vol_pct < ew.ann_vol_pct
    assert all(m.delta_sharpe == pytest.approx(0.0, abs=0.05) for m in audit.marginals)
