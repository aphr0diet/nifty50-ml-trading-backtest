"""Technical features. Every feature at date t uses information up to the close of t."""
from __future__ import annotations

import numpy as np
import pandas as pd


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def build_features(px: pd.DataFrame, horizon=1):
    c = px["Close"]
    r = np.log(c).diff()
    f = pd.DataFrame(index=px.index)
    for k in (1, 2, 3, 5, 10, 21):
        f[f"ret_{k}d"] = np.log(c / c.shift(k))
    for w in (5, 20, 50, 200):
        f[f"px_ma{w}"] = c / c.rolling(w).mean() - 1
    f["ma20_ma50"] = c.rolling(20).mean() / c.rolling(50).mean() - 1
    f["ma50_ma200"] = c.rolling(50).mean() / c.rolling(200).mean() - 1
    f["vol_10d"] = r.rolling(10).std() * np.sqrt(252)
    f["vol_21d"] = r.rolling(21).std() * np.sqrt(252)
    f["vol_ratio"] = f["vol_10d"] / r.rolling(63).std().mul(np.sqrt(252))
    f["rsi_14"] = rsi(c) / 100
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    f["bb_pctb"] = (c - (mid - 2 * sd)) / (4 * sd)
    f["range_hl"] = (px["High"] - px["Low"]) / c
    f["gap"] = px["Open"] / c.shift(1) - 1
    if "Volume" in px and px["Volume"].gt(0).mean() > 0.9:
        f["vol_chg_5d"] = np.log(px["Volume"].replace(0, np.nan)).diff(5)
    f["dow"] = px.index.dayofweek

    fwd = np.log(c.shift(-horizon) / c)
    target = (fwd > 0).astype(int).where(fwd.notna())
    data = f.assign(fwd_ret=fwd, target=target).replace([np.inf, -np.inf], np.nan)
    return data.dropna()
