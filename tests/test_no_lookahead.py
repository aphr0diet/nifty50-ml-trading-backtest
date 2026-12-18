import numpy as np
import pandas as pd
import pytest

from algotrade import backtest as bt
from algotrade.data import synthetic_prices
from algotrade.features import build_features
from algotrade.model import pesaran_timmermann, walk_forward


@pytest.fixture(scope="module")
def px():
    return synthetic_prices(n=1500, seed=1)


def test_features_do_not_use_future_data(px):
    """Features at date t must not change when data after t is removed."""
    full = build_features(px).drop(columns=["target", "fwd_ret"])
    cut = px.index[1000]
    trunc = build_features(px.loc[:cut]).drop(columns=["target", "fwd_ret"])
    common = trunc.index.intersection(full.index)
    pd.testing.assert_frame_equal(full.loc[common], trunc.loc[common])


def test_target_is_next_day_direction(px):
    d = build_features(px, horizon=1)
    c = px["Close"]
    t = d.index[10]
    nxt = c.index[c.index.get_loc(t) + 1]
    assert d.loc[t, "target"] == int(c[nxt] > c[t])


def test_backtest_trades_next_day(px):
    close = px["Close"]
    sig = pd.Series(0, index=close.index)
    sig.iloc[100] = 1                      # signal at close of day 100
    res = bt.run(close, sig, cost_bps=0, rf_annual=0)
    assert res["position"].iloc[100] == 0 and res["position"].iloc[101] == 1
    assert res["strategy"].iloc[101] == pytest.approx(close.pct_change().iloc[101])


def test_costs_reduce_returns(px):
    close = px["Close"]
    s = bt.ma_crossover_signal(close, 10, 50)
    assert bt.run(close, s, 20)["equity"].iloc[-1] < bt.run(close, s, 0)["equity"].iloc[-1]


def test_walk_forward_trains_only_on_past(px):
    d = build_features(px, horizon=5)
    p = walk_forward(d, "logistic", first_test_year=d.index.year.min() + 3, horizon=5)
    assert p.index.min().year == d.index.year.min() + 3
    assert p.index.is_monotonic_increasing


def test_metrics_known_series():
    r = pd.Series([0.01] * 252)
    m = bt.metrics(r, rf_annual=0)
    assert m["cagr"] == pytest.approx(1.01 ** 252 - 1)
    assert m["max_drawdown"] == 0


def test_pesaran_timmermann_detects_skill():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    good = np.where(rng.random(2000) < 0.6, y, 1 - y)
    noise = rng.integers(0, 2, 2000)
    assert pesaran_timmermann(y, good)[1] < 0.01
    assert pesaran_timmermann(y, noise)[1] > 0.01
