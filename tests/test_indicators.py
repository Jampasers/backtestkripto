"""Unit tests verifying all 20 technical indicators against known reference values and invariants."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtestkripto.indicators import (
    adx,
    atr,
    bollinger_bands,
    cci,
    ema,
    historical_volatility,
    hma,
    ichimoku,
    keltner_channels,
    macd,
    mfi,
    obv,
    roc,
    rsi,
    sma,
    stochastic,
    volume_sma,
    vwap,
    williams_r,
    wma,
)


def test_sma_and_wma_reference_values() -> None:
    s = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
    res_sma = sma(s, 3)
    assert np.isnan(res_sma.iloc[0])
    assert np.isnan(res_sma.iloc[1])
    assert pytest.approx(res_sma.iloc[2], rel=1e-9) == 20.0
    assert pytest.approx(res_sma.iloc[4], rel=1e-9) == 40.0

    # WMA(3) on [10, 20, 30] = (1*10 + 2*20 + 3*30) / 6 = 140 / 6
    res_wma = wma(s, 3)
    assert pytest.approx(res_wma.iloc[2], rel=1e-9) == 140.0 / 6.0


def test_ema_and_hma_warmup_and_determinism(btc_df: pd.DataFrame) -> None:
    e1 = ema(btc_df["close"], 10)
    e2 = ema(btc_df["close"], 10)
    assert e1.iloc[:9].isna().all()
    assert e1.iloc[9:].notna().all()
    pd.testing.assert_series_equal(e1, e2)

    h = hma(btc_df["close"], 16)
    assert h.dropna().size > 250


def test_rsi_bounds_and_monotonic_uptrend() -> None:
    rising = pd.Series(np.linspace(100.0, 200.0, 40))
    r = rsi(rising, 14)
    assert r.iloc[-1] == pytest.approx(100.0, abs=1e-6)

    falling = pd.Series(np.linspace(200.0, 100.0, 40))
    rf = rsi(falling, 14)
    assert rf.iloc[-1] == pytest.approx(0.0, abs=1e-6)


def test_macd_and_roc_reference() -> None:
    s = pd.Series([100.0, 105.0, 110.0, 120.0, 125.0])
    r = roc(s, 2)
    assert np.isnan(r.iloc[1])
    assert r.iloc[2] == pytest.approx(10.0, rel=1e-9)  # (110-100)/100 * 100

    prices = pd.Series(np.linspace(100.0, 150.0, 60))
    m = macd(prices, 12, 26, 9)
    assert set(m.columns) == {"macd", "signal", "histogram"}
    assert (m["macd"].dropna() > 0).all()
    np.testing.assert_allclose(
        m["histogram"].dropna(),
        (m["macd"] - m["signal"]).dropna(),
        rtol=1e-9,
    )


def test_all_oscillators_and_volatility_indicators(btc_df: pd.DataFrame) -> None:
    h, lo, c, v = btc_df["high"], btc_df["low"], btc_df["close"], btc_df["volume"]

    adx_df = adx(h, lo, c, 14)
    assert adx_df["adx"].dropna().between(0.0, 100.0).all()

    ichi = ichimoku(h, lo, c)
    assert {"tenkan_sen", "kijun_sen", "senkou_span_a", "senkou_span_b"}.issubset(ichi.columns)

    st = stochastic(h, lo, c, 14, 3)
    assert st["stoch_k"].dropna().between(0.0, 100.0).all()

    wr = williams_r(h, lo, c, 14)
    assert wr.dropna().between(-100.0, 0.0).all()

    cci_s = cci(h, lo, c, 20)
    assert cci_s.dropna().size > 250

    atr_s = atr(h, lo, c, 14)
    assert (atr_s.dropna() > 0).all()

    bb = bollinger_bands(c, 20, 2.0)
    valid_bb = bb.dropna()
    assert (valid_bb["upper"] >= valid_bb["middle"]).all()
    assert (valid_bb["middle"] >= valid_bb["lower"]).all()

    kc = keltner_channels(h, lo, c, 20, 10, 2.0).dropna()
    assert (kc["upper"] >= kc["middle"]).all()

    hv = historical_volatility(c, 20)
    assert (hv.dropna() >= 0).all()

    obv_s = obv(c, v)
    assert len(obv_s) == len(c)

    vwap_s = vwap(h, lo, c, v, window=24)
    assert (vwap_s.dropna() > 0).all()

    mfi_s = mfi(h, lo, c, v, 14)
    assert mfi_s.dropna().between(0.0, 100.0).all()

    vsma = volume_sma(v, 20)
    assert (vsma.dropna() > 0).all()
