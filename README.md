# Cross-Asset Dependence and Dynamic Covariance Forecasting

**A comparative financial econometric study of equity, fixed income, gold, commodities and real estate markets.**


This project examines whether modelling time varying volatility and cross asset dependence improves one day ahead covariance forecasts relative to static historical estimates. It combines exploratory analysis, statistical diagnostics, conditional volatility estimation and chronological forecast evaluation across five asset classes.

**Key result:** DCC GARCH achieved the lowest mean Gaussian covariance loss (4.147042) among five candidate models over 251 validation trading days. CCC GARCH was a close second (4.238812). 

## Research questions

- Do the observed return distributions and temporal dynamics support conditional volatility modelling?
- Does dynamic covariance estimation improve forecast accuracy compared with a fixed historical covariance matrix?
- Does modelling conditional correlations add forecasting value beyond dynamic marginal volatility alone?

## Data and experimental design

| Ticker | Asset class | Market exposure |
|---|---|---|
| SPY | Equity | S&P 500 |
| TLT | Fixed income | Long-term US Treasury bonds |
| GLD | Gold | Gold bullion |
| DBC | Commodities | Broad commodity futures exposure |
| VNQ | Real estate | US real estate equities and REITs |

| Specification | Value |
|---|---|
| Source | Yahoo Finance via `yfinance`, adjusted daily closes |
| Price sample | 2021-12-10 to 2026-12-09 (inclusive) |
| Download bounds | `start="2021-12-10"`, `end="2026-12-10"` (exclusive end) |
| Observations |  1,253 complete daily return vectors |
| Missing prices | 0 in the reported download |
| Asset pairs | 10 unique pairs |
| Rolling window | 60 trading days |
| Annualization convention | 252 trading days |

| Sample | Dates (returns) | Observations | Role |
|---|---|---:|---|
| Training | 2021-12-13 to 2024-12-06 | 751 | Parameter estimation and initialization |
| Validation | 2024-12-09 to 2025-12-09 | 251 | Sequential forecast comparison |
| Reserved test | 2025-12-10 to 2026-12-09 | 251 | Not evaluated in this study |

The earlier diagnostics uses the complete sample and the model parameters are estimated using training data only. The reserved test period has therefore been seen descriptively, but has not been used to calculate forecast losses. It is not a completely untouched holdout.

## Methodology

| Research component | Methods | Purpose |
|---|---|---|
| Exploratory dependence | Covariance and correlation matrices, pairwise regression, rolling Pearson correlation | Measure linear relationships and their estimated variation |
| Stress analysis | Bottom 10% of SPY daily returns | Describe cross-asset relationships on equity stress days |
| Classical inference | Pearson t-test and Fisher Z confidence intervals | Establish a classical benchmark for significance and uncertainty |
| Distribution diagnostics | Skewness, excess kurtosis, Jarque–Bera | Investigate departures from normality |
| Stationarity diagnostics | ADF and KPSS | Investigate unit roots and level stationarity |
| Temporal dependence | Return ACF, Ljung–Box, Pearson correlation influence series | Investigate dependence relevant to return dynamics and correlation inference |
| Volatility diagnostics | Squared-return ACF, Engle ARCH-LM | Assess evidence of conditional variance dynamics |
| Forecasting | Historical, rolling, EWMA, CCC-GARCH, DCC-GARCH | Compare one-step-ahead covariance forecasts |
| Evaluation | Gaussian covariance loss, QLIKE, positive-definiteness checks | Assess validation forecast performance and matrix admissibility |

## Empirical evidence motivating the models

- **Non-normality:** All five marginal return series reject normality under conventional Jarque-Bera calibration. SPY excess kurtosis is 8.6983 and GLD excess kurtosis is 5.8618.
- **Stationarity:** ADF rejects the unit root null for every asset; KPSS does not reject level stationarity (reported upper table bound p-values correspond to p > 0.10). This does not establish joint covariance stationarity.
- **Weak directional dependence:** SPY lag 1 return ACF is -0.0338, compared with a squared return ACF of 0.1892.
- **Conditional volatility:** All five assets reject the ARCH-LM null at both 5 and 20 lags under conventional calibration. This motivates dynamic variance forecasts.
- **Dependence in correlation estimation:** All ten Pearson influence series Ljung-Box tests reject at lag 20 before adjustment. Classical correlation inference is therefore retained as a benchmark, not treated as dependence-robust.
- **Estimated correlation variation:** SPY-TLT 60 day correlations range from -0.393 to +0.561; GLD–SPY from -0.596 to +0.804. This motivates testing dynamic correlation models but is not a formal structural break result.

### Stress-period dependence

Stress days are the bottom 10% of SPY returns (threshold approximately −1.2%; 126 stress days and 1,127 other days).

| SPY relative to | Full sample | Other days | Stress days | Change |
|---|---:|---:|---:|---:|
| TLT | 0.095 | 0.119 | -0.009 | -0.128 |
| GLD | 0.182 | 0.162 | 0.056 | -0.106 |
| DBC | 0.137 | 0.071 | 0.268 | +0.197 |
| VNQ | 0.642 | 0.554 | 0.530 | -0.024 |

These are retrospective conditional sample correlations, not verified hedge returns or evidence of causality. The threshold is calculated from the full sample and is not a live forecasting signal.

## Covariance forecasting models

Returns are multiplied by 100 for numerical scaling, and the common mean is estimated from training data. Let $\epsilon_t$ denote returns minus that fixed mean and $H_t$ the covariance forecast made before observation $t$.

| Model | Specification |
|---|---|
| Historical | Fixed training period second-moment matrix |
| Rolling | Second moment matrix of the previous 60 innovations around the training mean |
| EWMA | Exponentially weighted covariance, decay factor 0.94 |
| CCC-GARCH | GARCH(1,1) marginal variance forecasts with constant conditional correlations |
| DCC-GARCH | Same GARCH variances with a recursively updated conditional correlation matrix |

EWMA updates the covariance using the preceding innovation:

$$H_t=\lambda H_{t-1}+(1-\lambda)\epsilon_{t-1}\epsilon_{t-1}^{\top}.$$

For each asset, Gaussian quasi maximum likelihood is used to estimate GARCH(1,1):

$$h_{i,t}=\omega_i+\alpha_i\epsilon_{i,t-1}^2+\beta_i h_{i,t-1}.$$

CCC and DCC both use $H_t=D_tR_tD_t$, where $D_t$ contains the GARCH conditional standard deviations. CCC fixes $R_t=R$; DCC estimates the correlation state from standardized residuals $z_t=D_t^{-1}\epsilon_t$:

$$Q_t=(1-a-b)\bar Q+a z_{t-1}z_{t-1}^{\top}+bQ_{t-1},$$

$$R_t=\operatorname{diag}(Q_t)^{-1/2}Q_t\operatorname{diag}(Q_t)^{-1/2}.$$

The DCC parameters are estimated using constrained numerical optimization with multiple starting values ($a,b\geq0$ and $a+b\leq0.999$ in the implementation). All parameters remain fixed during validation; volatility and correlation states update only after each day's return is observed.

## Results

### Covariance forecast accuracy

![Validation Gaussian covariance loss for the five competing models](figures/covariance_forecast_accuracy.png)

*Figure 1. Reported Stage 11 validation results, 251 observations per model. Lower loss is better.*

| Rank | Model | Mean Gaussian loss ↓ | Mean QLIKE ↓ | Positive-definite forecasts |
|---:|---|---:|---:|---:|
| 1 | **DCC-GARCH** | **4.147042** | **0.981055** | 251/251 |
| 2 | CCC-GARCH | 4.238812 | **0.981055** | 251/251 |
| 3 | EWMA | 4.755898 | 1.006170 | 251/251 |
| 4 | Rolling | 4.795820 | 1.086248 | 251/251 |
| 5 | Historical | 5.478052 | 1.212677 | 251/251 |

The evaluation uses Gaussian covariance loss $\log|H_t|+\epsilon_t^{\top}H_t^{-1}\epsilon_t$ and marginal QLIKE $\log h_{i,t}+\epsilon_{i,t}^2/h_{i,t}$. Scores use percentage-return units consistently; the absolute score depends on the return scale. Comparisons are made using loss differences rather than interpreting ratios of these losses as percentage improvements in forecast accuracy.

DCC-GARCH reduces mean Gaussian loss by **1.331010** relative to historical covariance and **0.091770** relative to CCC-GARCH. All 1,255 forecast matrices passed the positive definiteness check. The loss advantage over CCC suggests incremental value from dynamic dependence on this validation sample, but no formal significance test of the loss differential has been performed.

### Conditional variance forecasts

| Asset | GARCH (CCC/DCC) | EWMA | Rolling | Historical |
|---|---:|---:|---:|---:|
| DBC | **0.858307** | 0.921103 | 0.914161 | 1.012876 |
| GLD | **1.306450** | 1.325445 | 1.488059 | 1.630058 |
| SPY | **1.076291** | 1.161610 | 1.361111 | 1.460906 |
| TLT | 0.512087 | 0.447406 | **0.446975** | 0.704441 |
| VNQ | **1.152141** | 1.175286 | 1.220938 | 1.255104 |

GARCH gives the lowest reported QLIKE for four of the five assets and the best aggregate marginal score. CCC and DCC share the same variance forecasts; their identical QLIKE values do not imply identical covariance forecasts.

### Estimated parameters

| Asset | Omega | Alpha | Beta | Alpha + Beta |
|---|---:|---:|---:|---:|
| DBC | 0.033667 | 0.109484 | 0.870717 | 0.980201 |
| GLD | 0.039161 | 0.044118 | 0.910262 | 0.954380 |
| SPY | 0.009673 | 0.067796 | 0.923546 | 0.991342 |
| TLT | 0.020230 | 0.031693 | 0.952493 | 0.984185 |
| VNQ | 0.021756 | 0.040028 | 0.947280 | 0.987307 |

All fitted GARCH persistence estimates are below unity. SPY has the highest fitted persistence (0.991342); GLD has the lowest (0.954380).

DCC estimation converged with $a=0.020065$, $b=0.961035$, and $a+b=0.981099$. The relatively high persistence is consistent with the smoother dependence trajectories observed in the reported comparison plots.

## Conclusion

The research findings support the use of dynamic covariance models based on actual market data rather than theoretical assumptions alone. All dynamic models performed better than the traditional historical covariance model during the validation period. GARCH provided better volatility forecasts for most assets, while DCC-GARCH showed a slight improvement over CCC-GARCH in forecasting covariance. Although DCC-GARCH performed best during the validation period, this does not mean it will always outperform other models under different market conditions.


From the repository root, using PowerShell on Windows:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe analysis.py
```

## Tools

Python · NumPy · pandas · SciPy · statsmodels · Arch · Matplotlib · yfinance
