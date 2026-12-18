"""End-to-end: data -> features -> walk-forward models -> backtests -> dashboard.

    python run_pipeline.py                 # downloads NIFTY 50 via yfinance (Colab / local with internet)
    python run_pipeline.py --offline       # synthetic prices, for a smoke test without internet
    python run_pipeline.py --update-readme # also writes the results table into README.md
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from algotrade import backtest as bt  # noqa: E402
from algotrade import dashboard, plots  # noqa: E402
from algotrade.data import load_nifty, synthetic_prices  # noqa: E402
from algotrade.features import build_features  # noqa: E402
from algotrade.model import MODELS, evaluate, walk_forward  # noqa: E402

START, END, FIRST_TEST_YEAR = "2010-01-01", "2024-12-31", 2016


def main(offline=False, out="reports"):
    out = ROOT / out
    (out / "figures").mkdir(parents=True, exist_ok=True)
    px = synthetic_prices() if offline else load_nifty(START, END)
    close = px["Close"]
    split = pd.Timestamp(f"{FIRST_TEST_YEAR}-01-01")

    # 1. direction models -------------------------------------------------
    model_rows, preds = [], {}
    for h in (1, 5):
        data = build_features(px, horizon=h)
        for name in MODELS:
            p = walk_forward(data, name, FIRST_TEST_YEAR, horizon=h)
            preds[(name, h)] = p
            model_rows.append({"model": name, "horizon_days": h, **evaluate(p)})
    models = pd.DataFrame(model_rows)
    models.round(4).to_csv(out / "model_evaluation.csv", index=False)
    best = models[models.horizon_days == 1].sort_values("roc_auc").iloc[-1]["model"]

    # permutation importance on the last test year for the best daily model
    from sklearn.inspection import permutation_importance
    data1 = build_features(px, horizon=1)
    X, y = data1.drop(columns=["target", "fwd_ret"]), data1["target"]
    last = data1.index.year == data1.index.year.max()
    m = MODELS[best]().fit(X[~last].iloc[:-1], y[~last].iloc[:-1])
    pi = permutation_importance(m, X[last], y[last], scoring="roc_auc", n_repeats=20, random_state=0)
    imp = pd.Series(pi.importances_mean, index=X.columns)

    # 2. moving-average crossover -----------------------------------------
    grid = bt.parameter_grid(close[:split], [10, 20, 50, 100], [50, 100, 150, 200, 250])
    grid.round(4).to_csv(out / "ma_grid_in_sample.csv", index=False)
    sel = grid.sort_values("sharpe").iloc[-1]
    fast, slow = int(sel.fast), int(sel.slow)

    canonical = bt.run(close, bt.ma_crossover_signal(close, 50, 200))
    chosen = bt.run(close, bt.ma_crossover_signal(close, fast, slow))
    ml_signal = preds[(best, 1)]["pred"]
    ml = bt.run(close[ml_signal.index[0]:], ml_signal)

    def m_(frame, col="strategy", start=None):
        f = frame if start is None else frame[start:]
        r = f[col] if col == "strategy" else f["ret"]
        return bt.metrics(r.iloc[1:], position=f["position"] if col == "strategy" else None)

    perf = pd.DataFrame({
        "Buy & hold (full)": m_(canonical, "bh", close.index[200]),
        "MA 50/200 (full)": m_(canonical, start=close.index[200]),
        "Buy & hold (OOS)": m_(canonical, "bh", split),
        "MA 50/200 (OOS)": m_(canonical, start=split),
        f"MA {fast}/{slow} selected IS (OOS)": m_(chosen, start=split),
        f"ML {best} (OOS)": m_(ml),
    }).T
    perf.round(4).to_csv(out / "strategy_performance.csv")

    # 3. figures + dashboard ----------------------------------------------
    plots.equity_curves({"Buy & hold": canonical["bh_equity"][close.index[200]:],
                         "MA 50/200": canonical["equity"][close.index[200]:]},
                        out / "figures/equity_full.png", "MA 50/200 crossover vs buy & hold")
    plots.equity_curves({"Buy & hold": canonical["bh_equity"][split:], "MA 50/200": canonical["equity"][split:],
                         f"MA {fast}/{slow}": chosen["equity"][split:], f"ML ({best})": ml["equity"]},
                        out / "figures/equity_oos.png", f"Out-of-sample {FIRST_TEST_YEAR}-{close.index[-1].year}")
    plots.accuracy_by_year(preds[(best, 1)], out / "figures/accuracy_by_year.png")
    plots.grid_heatmap(grid, out / "figures/ma_grid_sharpe.png")
    plots.feature_importance(imp, out / "figures/feature_importance.png")
    dashboard.build(close, canonical, ml.reindex(close.index), 50, 200, out / "risk_dashboard.html")
    dashboard.monthly_returns_table(canonical["strategy"]).round(4).to_csv(out / "ma_monthly_returns.csv")

    b1 = models[(models.model == best) & (models.horizon_days == 1)].iloc[0]
    b5 = models[models.horizon_days == 5].sort_values("roc_auc").iloc[-1]
    res = {
        "data": "synthetic (offline)" if offline else f"NIFTY 50 ({close.index[0].date()} to {close.index[-1].date()})",
        "best_daily_model": best,
        "daily_accuracy": float(b1.accuracy), "daily_auc": float(b1.roc_auc),
        "daily_baseline_majority": float(b1.baseline_majority), "daily_pt_p": float(b1.pt_p_value),
        "weekly_best_model": b5.model, "weekly_accuracy": float(b5.accuracy), "weekly_auc": float(b5.roc_auc),
        "weekly_baseline_majority": float(b5.baseline_majority),
        "ma_50_200_cagr_full": float(perf.loc["MA 50/200 (full)", "cagr"]),
        "buy_hold_cagr_full": float(perf.loc["Buy & hold (full)", "cagr"]),
        "ma_50_200_sharpe_full": float(perf.loc["MA 50/200 (full)", "sharpe"]),
        "ma_50_200_maxdd_full": float(perf.loc["MA 50/200 (full)", "max_drawdown"]),
        "buy_hold_maxdd_full": float(perf.loc["Buy & hold (full)", "max_drawdown"]),
        "selected_window_in_sample": [fast, slow],
    }
    json.dump(res, open(out / "results.json", "w"), indent=2)
    return res, models, perf


def update_readme(res, models, perf):
    p = ROOT / "README.md"
    txt = p.read_text()
    mt = models.copy()
    mt["accuracy"] = (mt.accuracy * 100).round(1).astype(str) + "%"
    mt["baseline"] = (mt.baseline_majority * 100).round(1).astype(str) + "%"
    mt["AUC"] = mt.roc_auc.round(3)
    mt["PT p-value"] = mt.pt_p_value.round(3)
    model_md = mt[["model", "horizon_days", "accuracy", "baseline", "AUC", "PT p-value"]].to_markdown(index=False)
    pf = perf[["cagr", "ann_vol", "sharpe", "max_drawdown", "exposure"]].copy()
    for c in ["cagr", "ann_vol", "max_drawdown", "exposure"]:
        pf[c] = (pf[c] * 100).round(1).astype(str) + "%"
    pf["sharpe"] = pf["sharpe"].round(2)
    block = (f"<!-- RESULTS:START -->\n*Data: {res['data']}. Generated by `run_pipeline.py --update-readme`.*\n\n"
             f"**Direction models (walk-forward, test {FIRST_TEST_YEAR}–2024)**\n\n{model_md}\n\n"
             f"**Strategies (10 bps per side, idle cash at 6.5%)**\n\n{pf.to_markdown()}\n<!-- RESULTS:END -->")
    txt = re.sub(r"<!-- RESULTS:START -->.*<!-- RESULTS:END -->", block, txt, flags=re.S)
    p.write_text(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--update-readme", action="store_true")
    a = ap.parse_args()
    res, models, perf = main(offline=a.offline, out="reports_offline" if a.offline else "reports")
    print(models.round(3).to_string(index=False))
    print(perf.round(3).to_string())
    print(json.dumps(res, indent=2))
    if a.update_readme and not a.offline:
        update_readme(res, models, perf)
