# NIFTY 50 — ML Direction Forecasting & Moving-Average Backtest

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/nifty50-ml-trading-backtest/blob/main/notebooks/nifty50_forecasting_and_backtest.ipynb)
[![tests](https://github.com/YOUR_USERNAME/nifty50-ml-trading-backtest/actions/workflows/tests.yml/badge.svg)](https://github.com/YOUR_USERNAME/nifty50-ml-trading-backtest/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-orange)
![Plotly](https://img.shields.io/badge/Plotly-dashboard-3F4F75)

This project asks two questions about the NIFTY 50 index (2010–2024):

1. **Can a classifier on technical features forecast the direction of the next day's (or next week's) move better than chance?** Models are evaluated walk-forward and compared against naive baselines with formal significance tests.
2. **How does a moving-average crossover perform once transaction costs and look-ahead bias are handled properly?** The results feed an interactive Plotly risk dashboard.

Course context: *Securities Analysis & Portfolio Management* and *Derivatives & Risk Management*, BITS Pilani Hyderabad.

## Results

<!-- RESULTS:START -->
*Run `python run_pipeline.py --update-readme` (or the Colab notebook) to populate this section from live NIFTY 50 data.*
<!-- RESULTS:END -->

<p align="center">
  <img src="reports/figures/equity_full.png" width="48%"/>
  <img src="reports/figures/accuracy_by_year.png" width="48%"/>
</p>
<p align="center">
  <img src="reports/figures/ma_grid_sharpe.png" width="44%"/>
  <img src="reports/figures/feature_importance.png" width="38%"/>
</p>

The interactive dashboard (price with signals, equity curves, drawdowns, rolling Sharpe and volatility) is saved to `reports/risk_dashboard.html`.

## How the evaluation avoids the usual traps

| Pitfall | What this repo does |
|---|---|
| Look-ahead in features | Every feature at *t* uses data up to the close of *t*. A unit test truncates the series and checks that past features are unchanged. |
| Look-ahead in trading | The position decided at *t*'s close earns the return from *t* to *t+1* (`signal.shift(1)`). This is tested. |
| Label overlap | For 5-day targets the walk-forward leaves a *horizon*-day gap between the last training label and the first test date. |
| Random K-fold on time series | Expanding-window walk-forward with yearly refits: train 2010–2015, then test 2016, 2017, … 2024. |
| "Accuracy" with no baseline | Every model is compared with the majority-class rate (always predicting "up"), along with AUC and the **Pesaran–Timmermann** test of directional predictability. |
| Parameter snooping | MA windows are chosen on 2010–2015 Sharpe only and then reported on 2016–2024. The canonical 50/200 is reported as well. |
| Frictionless backtests | 10 bps per side on every position change. Idle capital earns a 6.5% T-bill rate. |

## Method

**Features (22).** Log returns over 1/2/3/5/10/21 days; price relative to its 5/20/50/200-day SMA; SMA20/SMA50 and SMA50/SMA200 spreads; 10- and 21-day realised volatility and the 10/63-day volatility ratio; RSI(14); MACD histogram; Bollinger %b; high-low range; overnight gap; 5-day change in volume; day of week.

**Targets.** 1[ln(P_{t+h}/P_t) > 0] for h = 1 and h = 5 trading days.

**Models.** L2-regularised logistic regression (standardised), a random forest (depth 5, min leaf 50) and gradient boosting (depth 2, 300 trees, learning rate 0.03). All are deliberately shallow, because the signal-to-noise ratio in daily index returns is very low.

**Strategies.**
* MA crossover: long when SMA_fast > SMA_slow, otherwise in cash.
* ML signal: long when P(up) > 0.5 from the best walk-forward model.

Metrics are CAGR, annualised volatility, Sharpe and Sortino (excess of 6.5%), maximum drawdown, Calmar, exposure and trades per year. The derivations are in [`docs/methodology.md`](docs/methodology.md).

## Reproduce

```bash
pip install -r requirements.txt
python run_pipeline.py --update-readme   # downloads ^NSEI via yfinance, ~1 min
python run_pipeline.py --offline         # smoke test on synthetic prices, no internet needed
pytest -q                                # look-ahead, cost, walk-forward and metric tests
```

## Layout

```
├── src/algotrade/
│   ├── data.py         # yfinance download + cache; synthetic two-regime series for tests
│   ├── features.py     # 22 technical features, leakage-safe
│   ├── model.py        # walk-forward classifiers, Pesaran–Timmermann test, evaluation
│   ├── backtest.py     # vectorised long/flat backtest with costs, risk metrics, parameter grid
│   ├── dashboard.py    # Plotly risk dashboard
│   └── plots.py
├── run_pipeline.py
├── notebooks/nifty50_forecasting_and_backtest.ipynb
├── reports/            # CSVs, figures, risk_dashboard.html
├── docs/methodology.md
└── tests/
```

## Limitations

* **Index, not a tradable instrument.** NIFTY 50 is an index. A live version would trade NIFTYBEES or index futures, which adds tracking error, roll cost and margin.
* **Weak-form efficiency.** Directional accuracy on a liquid index is expected to sit only slightly above the base rate. The useful output here is the *test*: whether any edge is statistically distinguishable from zero.
* **Single market, single period.** The results are not stress-tested across other indices or a pre-2010 sample.

## References

* Pesaran, M. H. & Timmermann, A. (1992). A simple nonparametric test of predictive performance. *Journal of Business & Economic Statistics*, 10(4).
* Brock, W., Lakonishok, J. & LeBaron, B. (1992). Simple technical trading rules and the stochastic properties of stock returns. *Journal of Finance*, 47(5).
* López de Prado, M. (2018). *Advances in Financial Machine Learning*, Wiley — Ch. 7 (cross-validation in finance).
* Bailey, D., Borwein, J., López de Prado, M. & Zhu, Q. (2014). The probability of backtest overfitting. *Journal of Computational Finance*.
* Faber, M. (2007). A quantitative approach to tactical asset allocation. *Journal of Wealth Management*.

---
Rebuilt in December 2026 from my original project, whose files were lost.
