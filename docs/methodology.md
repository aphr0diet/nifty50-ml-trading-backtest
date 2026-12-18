# Methodology

## Data
`^NSEI` daily OHLCV from Yahoo Finance via `yfinance`, 2010-01-01 to 2024-12-31, split-adjusted (an index has no dividends to adjust). The data is cached to `data/` after the first download.

## Walk-forward protocol
For each test year $Y \ge 2016$:
1. Train on all observations dated before the first trading day of $Y$, minus a gap of $h$ days so that no training label overlaps the test period.
2. Predict every day of $Y$ with the frozen model.
3. Concatenate the yearly predictions into one out-of-sample series of about 2,200 days.

## Evaluation
* **Accuracy vs baseline.** For a series that rises on a fraction $\pi$ of days, always predicting "up" scores $\max(\pi, 1-\pi)$. A model is only useful if it beats this, so a one-sided binomial test against $\max(\pi,1-\pi)$ is reported.
* **ROC-AUC.** This uses the probabilities rather than the 0.5 cut-off.
* **Pesaran–Timmermann.** Let $\hat P$ be the hit rate, and let $P_* = p_y p_x + (1-p_y)(1-p_x)$ be the hit rate expected under independence. Then
$$ PT = \frac{\hat P - P_*}{\sqrt{\hat V(\hat P) - \hat V(P_*)}} \xrightarrow{d} N(0,1). $$
This tests whether the predicted and realised directions are dependent, which is a stricter question than whether accuracy exceeds 50%.

## Backtest
$$ r^{s}_{t+1} = w_t\, r_{t+1} + (1-w_t)\,\frac{r_f}{252} - c\,|w_t - w_{t-1}|, \qquad w_t\in\{0,1\} $$
with $c$ = 10 bps and $r_f$ = 6.5%. Here $w_t$ is set from information at the close of $t$.

| Metric | Definition |
|---|---|
| CAGR | $(V_T/V_0)^{252/N}-1$ |
| Sharpe | $\sqrt{252}\,\overline{(r-r_f/252)}/\sigma(r)$ |
| Sortino | annualised mean excess / annualised downside deviation |
| Max drawdown | $\min_t V_t/\max_{s\le t}V_s - 1$ |
| Calmar | CAGR / \|MaxDD\| |

## Parameter selection
The grid is fast ∈ {10, 20, 50, 100} × slow ∈ {50, 100, 150, 200, 250} with fast < slow. It is evaluated on 2010–2015 only, the highest-Sharpe pair is selected, and that pair is then reported on 2016–2024 next to the textbook 50/200.
