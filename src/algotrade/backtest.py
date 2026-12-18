"""Vectorised long/flat backtests with transaction costs."""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def ma_crossover_signal(close: pd.Series, fast=50, slow=200):
    """1 when the fast SMA is above the slow SMA at the close; traded next day."""
    return (close.rolling(fast).mean() > close.rolling(slow).mean()).astype(int)


def run(close: pd.Series, signal: pd.Series, cost_bps=10.0, rf_annual=0.065):
    """Position decided at t's close is held over t+1 (signal shifted one day: no look-ahead).
    Cost charged on every change in position, `cost_bps` per side."""
    ret = close.pct_change().fillna(0)
    pos = signal.reindex(close.index).shift(1).fillna(0)
    turnover = pos.diff().abs().fillna(pos.iloc[0])
    strat = pos * ret - turnover * cost_bps / 1e4
    cash = (1 - pos) * rf_annual / TRADING_DAYS                 # idle capital earns the T-bill rate
    strat_total = strat + cash
    return pd.DataFrame({"ret": ret, "position": pos, "strategy": strat_total,
                         "equity": (1 + strat_total).cumprod(), "bh_equity": (1 + ret).cumprod()})


def metrics(daily: pd.Series, rf_annual=0.065, position=None):
    daily = daily.dropna()
    n_years = len(daily) / TRADING_DAYS
    eq = (1 + daily).cumprod()
    cagr = eq.iloc[-1] ** (1 / n_years) - 1
    vol = daily.std() * np.sqrt(TRADING_DAYS)
    excess = daily - rf_annual / TRADING_DAYS
    sharpe = excess.mean() / daily.std() * np.sqrt(TRADING_DAYS)
    downside = daily[daily < 0].std() * np.sqrt(TRADING_DAYS)
    dd = eq / eq.cummax() - 1
    out = {
        "cagr": cagr, "ann_vol": vol, "sharpe": sharpe,
        "sortino": (excess.mean() * TRADING_DAYS) / downside if downside > 0 else np.nan,
        "max_drawdown": dd.min(), "calmar": cagr / abs(dd.min()) if dd.min() < 0 else np.nan,
        "hit_rate": (daily[position.reindex(daily.index) > 0] > 0).mean() if position is not None
        else (daily > 0).mean(),
        "var_95_1d": -np.quantile(daily, 0.05),
    }
    if position is not None:
        out["exposure"] = position.mean()
        out["trades_per_year"] = position.diff().abs().sum() / 2 / n_years
    return out


def parameter_grid(close, fasts, slows, cost_bps=10.0):
    rows = []
    for f in fasts:
        for s in slows:
            if f >= s:
                continue
            bt = run(close, ma_crossover_signal(close, f, s), cost_bps)
            m = metrics(bt["strategy"].iloc[s:])
            rows.append({"fast": f, "slow": s, "cagr": m["cagr"], "sharpe": m["sharpe"], "max_dd": m["max_drawdown"]})
    return pd.DataFrame(rows)
