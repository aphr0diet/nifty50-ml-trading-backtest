"""Interactive Plotly risk dashboard (standalone HTML)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def build(close, bt_ma, bt_ml, fast, slow, path, title="NIFTY 50 — strategy risk dashboard"):
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        row_heights=[0.34, 0.26, 0.2, 0.2],
                        subplot_titles=("Price, moving averages and crossover signals", "Growth of Rs 1",
                                        "Drawdown", "Rolling 1-year Sharpe / volatility"))
    ma_f, ma_s = close.rolling(fast).mean(), close.rolling(slow).mean()
    fig.add_trace(go.Scatter(x=close.index, y=close, name="NIFTY 50", line=dict(width=1, color="#444")), 1, 1)
    fig.add_trace(go.Scatter(x=close.index, y=ma_f, name=f"SMA {fast}", line=dict(width=1)), 1, 1)
    fig.add_trace(go.Scatter(x=close.index, y=ma_s, name=f"SMA {slow}", line=dict(width=1)), 1, 1)
    chg = bt_ma["position"].diff()
    buys, sells = chg[chg > 0].index, chg[chg < 0].index
    fig.add_trace(go.Scatter(x=buys, y=close.reindex(buys), mode="markers", name="enter",
                             marker=dict(symbol="triangle-up", size=9, color="green")), 1, 1)
    fig.add_trace(go.Scatter(x=sells, y=close.reindex(sells), mode="markers", name="exit",
                             marker=dict(symbol="triangle-down", size=9, color="red")), 1, 1)

    curves = {"Buy & hold": bt_ma["bh_equity"], f"MA {fast}/{slow}": bt_ma["equity"]}
    if bt_ml is not None:
        curves["ML signal"] = bt_ml["equity"]
    for name, eq in curves.items():
        fig.add_trace(go.Scatter(x=eq.index, y=eq / eq.iloc[0], name=name), 2, 1)
        dd = eq / eq.cummax() - 1
        fig.add_trace(go.Scatter(x=dd.index, y=dd * 100, name=f"DD {name}", showlegend=False, fill="tozeroy",
                                 line=dict(width=0.8)), 3, 1)
    r = bt_ma["strategy"]
    roll_sharpe = (r.rolling(252).mean() - 0.065 / 252) / r.rolling(252).std() * np.sqrt(252)
    roll_vol = bt_ma["ret"].rolling(252).std() * np.sqrt(252)
    fig.add_trace(go.Scatter(x=r.index, y=roll_sharpe, name="rolling Sharpe (MA)"), 4, 1)
    fig.add_trace(go.Scatter(x=r.index, y=roll_vol, name="rolling vol (index)", line=dict(dash="dot")), 4, 1)
    fig.update_yaxes(type="log", row=1, col=1)
    fig.update_yaxes(title_text="%", row=3, col=1)
    fig.update_layout(height=1100, title=title, template="plotly_white", hovermode="x unified",
                      legend=dict(orientation="h", y=1.03))
    fig.write_html(path, include_plotlyjs="cdn")
    return fig


def monthly_returns_table(daily: pd.Series):
    m = (1 + daily).resample("ME").prod() - 1
    t = m.to_frame("r").assign(year=m.index.year, month=m.index.strftime("%b"))
    return t.pivot(index="year", columns="month", values="r")[
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]]
