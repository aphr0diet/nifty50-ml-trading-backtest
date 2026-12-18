"""Price data: yfinance download with a local cache, plus a synthetic series for tests."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path(__file__).resolve().parents[2] / "data"


def load_nifty(start="2010-01-01", end="2024-12-31", ticker="^NSEI", refresh=False):
    path = CACHE / f"{ticker.strip('^').lower()}_{start[:4]}_{end[:4]}.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col=0, parse_dates=True)
    import yfinance as yf
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
    df.index.name = "Date"
    path.parent.mkdir(exist_ok=True)
    df.to_csv(path)
    return df


def synthetic_prices(n=3000, seed=0, start="2010-01-04"):
    """Two-regime GBM with mild momentum; used only for tests and offline runs."""
    rng = np.random.default_rng(seed)
    regime = np.zeros(n, dtype=int)
    for t in range(1, n):
        regime[t] = regime[t - 1] if rng.random() > 0.01 else 1 - regime[t - 1]
    mu = np.where(regime == 0, 0.0006, -0.0004)
    sig = np.where(regime == 0, 0.009, 0.017)
    eps = rng.standard_normal(n)
    r = np.empty(n)
    r[0] = mu[0] + sig[0] * eps[0]
    for t in range(1, n):
        r[t] = mu[t] + 0.05 * r[t - 1] + sig[t] * eps[t]
    close = 5000 * np.exp(np.cumsum(r))
    idx = pd.bdate_range(start, periods=n)
    hi = close * (1 + np.abs(rng.normal(0, 0.004, n)))
    lo = close * (1 - np.abs(rng.normal(0, 0.004, n)))
    op = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.002, n))
    vol = rng.lognormal(19, 0.3, n)
    return pd.DataFrame({"Open": op, "High": hi, "Low": lo, "Close": close, "Volume": vol}, index=idx)
