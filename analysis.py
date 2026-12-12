import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import acf
from arch import arch_model
from scipy.optimize import minimize
import sys
import io
import csv
import os
from itertools import combinations
from pathlib import Path


tickers = ["SPY", "TLT", "GLD", "DBC", "VNQ"]
asset_pairs = list(combinations(tickers, 2))
figure_dir = Path(__file__).resolve().parent / "figures"
figure_dir.mkdir(parents=True, exist_ok=True)

print("Assets:", tickers)
data = yf.download(
    tickers,
    start="2021-12-10",
    end="2026-12-10",
    auto_adjust=True,
    progress=False)

price = data["Close"]
print("\nFirst five observations:")
print(price.head())
print("\nData shape:")
print(price.shape)
print("\nFirst Date:")
print(price.index[0])
print("\nLast Date:")
print(price.index[-1])
print("\nMissing Values:")
print(price.isna().sum())
print("\nNumber of observations before cleaning:")
print(len(price))
prices = price.dropna()
print("\nNumber of observations after cleaning:")
print(len(prices))
returns = prices.pct_change().dropna()
print(returns)
print("\n Statistics:")
print(returns.describe())

spy_returns = returns["SPY"]
tlt_returns = returns["TLT"]

spy_tlt = pd.DataFrame({
    "SPY": spy_returns,
    "TLT": tlt_returns})

print("\nSPY and TLT returns:")
print((spy_tlt.head() * 100).round(2))

fig, axes = plt.subplots(5, 2,figsize=(14, 17))
axes = axes.flatten()
for ax, (asset_1, asset_2) in zip(axes, asset_pairs):
    x = returns[asset_1] * 100
    y = returns[asset_2] * 100
    ax.scatter(
        x,
        y,
        s=12,
        alpha=0.30,
        color="#2563EB",
        edgecolors="none")

    ax.axhline(
        y=0,
        color="grey",
        linewidth=0.8,
        linestyle="--")

    ax.axvline(
        x=0,
        color="grey",
        linewidth=0.8,
        linestyle="--")

    ax.set_title(f"{asset_1} vs {asset_2}",pad=10)

    ax.set_xlabel(f"{asset_1} Daily Return (%)")
    ax.set_ylabel(f"{asset_2} Daily Return (%)")
    ax.grid(alpha=0.15,linestyle="--")
    ax.set_axisbelow(True)
    ax.margins(0.05)

fig.suptitle(
    "Cross Asset Daily Return Relationships",
    fontsize=20,
    fontweight="bold",
    y=0.995)

plt.tight_layout(
    rect=[0, 0, 1, 0.955],
    h_pad=2.5,
    w_pad=2.5)

spy_mean = spy_returns.mean()
tlt_mean = tlt_returns.mean()

print("\nSPY Mean Daily Returns:")
print(spy_mean.round(5) *100)

print("\nTLT Mean Daily Returns:")
print(tlt_mean.round(5) * 100)

covariance = spy_returns.cov(tlt_returns)
print("\nSPY-TLT Covariance calculated by Pandas:")
print(covariance)

spy_std = spy_returns.std()
tlt_std = tlt_returns.std()

print("\nSPY Daily Standard Deviation:")
print(spy_std)

print("\nTLT Daily Standard Deviation:")
print(tlt_std)

correlation = spy_returns.corr(tlt_returns)
print("\nSPY-TLT Correlation:")
print(correlation)

slope, itnercept = np.polyfit(
    spy_returns * 100, tlt_returns * 100,1)

x_line= np.linspace(
    (spy_returns * 100).min(),
    (spy_returns  * 100).max(),100)

y_line = slope * x_line + itnercept

fig, axes = plt.subplots(5, 2,figsize=(14, 17))
axes = axes.flatten()
for ax, (asset_1, asset_2) in zip(axes, asset_pairs):
    x = returns[asset_1] * 100
    y = returns[asset_2] * 100

    pair_corr = x.corr(y)
    pair_slope, pair_intercept = np.polyfit(x,y,1)

    pair_x_line = np.linspace(x.min(),x.max(),200)
    pair_y_line = (
        pair_slope * pair_x_line
        + pair_intercept)

    r_squared = pair_corr**2
    ax.scatter(
        x,
        y,
        s=12,
        alpha=0.25,
        color="#2563EB",
        edgecolors="none")

    ax.plot(
        pair_x_line,
        pair_y_line,
        color="#DC2626",
        linewidth=2)

    ax.axhline(
        y=0,
        color="grey",
        linewidth=0.8,
        linestyle="--")

    ax.axvline(
        x=0,
        color="grey",
        linewidth=0.8,
        linestyle="--")

    statistical_text = (
        f"Pearson r = {pair_corr:.3f}\n"
        f"$R^2$ = {r_squared:.3f}\n"
        f"Slope = {pair_slope:.3f}")

    ax.text(
        0.04,
        0.96,
        statistical_text,
        transform=ax.transAxes,
        verticalalignment="top",
        horizontalalignment="left",
        fontsize=9,
        bbox={
            "boxstyle": "round,pad=0.5",
            "facecolor": "white",
            "edgecolor": "#CBD5E1",
            "alpha": 0.95
        })

    ax.set_title(f"{asset_1} vs {asset_2}",pad=10)
    ax.set_xlabel(f"{asset_1} Daily Return (%)")
    ax.set_ylabel(f"{asset_2} Daily Return (%)")
    ax.grid(alpha=0.15,linestyle="--")
    ax.set_axisbelow(True)

fig.suptitle(
    "Cross-Asset Linear Dependence Analysis",
    fontsize=20,
    fontweight="bold",y=0.995)

plt.tight_layout(
    rect=[0, 0, 1, 0.955],
    h_pad=1.5,w_pad=1.5)

cov_matrix = returns.cov()
print("\nDaily Covariance Matrix:")
print(cov_matrix)

annual_cov_matrix = cov_matrix *252

print("\nAnniualized Covariance Matrix:")
print(annual_cov_matrix)

corr_matrix = returns.corr()
print("\n Correlation Matrix:")
print(corr_matrix.round(3))

fig, ax = plt.subplots(figsize = (8,6)) 

heatmap = ax.imshow( 
    corr_matrix,
    vmin = -1,
    vmax = 1,
    cmap = "coolwarm"
) 

ax.set_xticks(range(len(corr_matrix.columns)))

ax.set_yticks(range(len(corr_matrix.index)))

ax.set_xticklabels(corr_matrix.columns)
ax.set_yticklabels(corr_matrix.index)

for i in range (len(corr_matrix.index)):
    for j in range(len(corr_matrix.columns)):
        value  = corr_matrix.iloc[i,j]
        ax.text(j, i, f"{value:.2f}", 
                ha= "center", va= "center" )

colorbar = fig.colorbar(
    heatmap,
    ax = ax
)        

colorbar.set_label("Correlation")

colorbar.set_ticks([-1,-0.5,0,0.5,1])

ax.set_title("Cross Asset Correlation Matrix")

plt.tight_layout()
#plt.show()

pairwise_corr = []

for i in range(len(corr_matrix.columns)):
    for j in range(i+1, len(corr_matrix.columns)):
        asset_1 = corr_matrix.columns[i]
        asset_2 = corr_matrix.columns[j]
        pair_correlation  = corr_matrix.iloc[i,j]
        pairwise_corr.append(
            {
                "Asset 1": asset_1,
                "Asset 2": asset_2,
                "Correlation": pair_correlation
            }
        )

pairwise_corr_df = pd.DataFrame(pairwise_corr)
pairwise_corr_df = pairwise_corr_df.sort_values(
    by = "Correlation"
)

print("\nUnique Assets Correlation:")
print(pairwise_corr_df.round(3))

lowest_corr_pair = pairwise_corr_df.iloc[0]
highest_corr_pair = pairwise_corr_df.iloc[-1]

print("\nLowest Correlation Pair:")
print(lowest_corr_pair)

print("\nHighest Correlation Pair:")
print(highest_corr_pair)

rolling_corr_spy_tlt = (
    returns["SPY"].rolling(window = 60).corr(returns["TLT"]))

print(rolling_corr_spy_tlt)
# ============================================================
# CROSS-ASSET ROLLING CORRELATION ANALYSIS
# ============================================================

rolling_window = 60

fig, axes = plt.subplots(
    5, 2,
    figsize=(16, 17),
    sharex=True,
    sharey=True
)

axes = axes.flatten()

# Store rolling correlations for future research

rolling_correlation_dict = {}

for ax, (asset_1, asset_2) in zip(axes, asset_pairs):

    # Calculate 60-day rolling correlation

    rolling_pair_corr = (
        returns[asset_1]
        .rolling(window=rolling_window)
        .corr(returns[asset_2])
    )

    # Retrieve full-sample correlation

    full_sample_corr = corr_matrix.loc[
        asset_1,
        asset_2
    ]

    # Store rolling correlation series

    pair_name = f"{asset_1}-{asset_2}"

    rolling_correlation_dict[pair_name] = (
        rolling_pair_corr
    )

    # Plot rolling correlation

    ax.plot(
        rolling_pair_corr.index,
        rolling_pair_corr,
        color="#2563EB",
        linewidth=1.4,
        label="60-Day Rolling Correlation"
    )

    # Full-sample correlation benchmark

    ax.axhline(
        y=full_sample_corr,
        color="#DC2626",
        linewidth=1.4,
        linestyle="--",
        label="Full-Sample Correlation"
    )

    # Zero-correlation reference line

    ax.axhline(
        y=0,
        color="grey",
        linewidth=0.9,
        linestyle=":",
        label="Zero Correlation"
    )

    # Highlight positive correlation periods

    ax.fill_between(
        rolling_pair_corr.index,
        0,
        rolling_pair_corr,
        where=(rolling_pair_corr >= 0),
        color="#2563EB",
        alpha=0.09
    )

    # Highlight negative correlation periods

    ax.fill_between(
        rolling_pair_corr.index,
        0,
        rolling_pair_corr,
        where=(rolling_pair_corr < 0),
        color="#DC2626",
        alpha=0.09
    )

    minimum_corr = rolling_pair_corr.min()

    maximum_corr = rolling_pair_corr.max()

    correlation_range = maximum_corr - minimum_corr

    statistical_text = (
        f"Full Sample: {full_sample_corr:.3f}\n"
        f"Min: {minimum_corr:.3f}\n"
        f"Max: {maximum_corr:.3f}\n"
        f"Range: {correlation_range:.3f}"
    )

    ax.text(0.02,0.04,statistical_text,
        transform=ax.transAxes,
        verticalalignment="bottom",
        fontsize=9,
        bbox={
            "boxstyle": "round,pad=0.4",
            "facecolor": "white",
            "edgecolor": "#CBD5E1",
            "alpha": 0.80
        })

    ax.set_title(f"{asset_1} vs {asset_2}",pad=10)
    ax.set_ylim(-1, 1)
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.set_ylabel("Correlation")
    ax.grid(alpha=0.15,linestyle="--")
    ax.set_axisbelow(True)
    ax.margins(x=0.01)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc="upper center",
    bbox_to_anchor=(0.5, 0.955),
    ncol=3,
    frameon=False,
    fontsize=11)

fig.suptitle(
    "Time Varying Cross Asset Correlations",
    fontsize=20,
    fontweight="bold",
    y=0.995)

fig.supxlabel("Date",fontsize=12)
plt.tight_layout(
    rect=[0, 0.02, 1, 0.935],
    h_pad=2.0,w_pad=2.0)

fig.savefig(
    figure_dir / "03_cross_asset_rolling_correlations.png",
    dpi=300,
    bbox_inches="tight")


stress_threshold = returns["SPY"].quantile(0.10)
stress_mask = (
    returns["SPY"] <= stress_threshold)
normal_mask = ~stress_mask
stress_returns = returns[stress_mask]
normal_returns = returns[normal_mask]

print("\nSPY Stress Threshold (%):")
print(round(stress_threshold * 100, 2))
print("\nTotal Trading Days:")
print(len(returns))
print("\nStress Days:")
print(len(stress_returns))
print("\nNormal Days:")
print(len(normal_returns))

stress_corr_matrix = stress_returns.corr()
normal_corr_matrix = normal_returns.corr()
comparison_assets = ["TLT", "GLD", "DBC", "VNQ"]
stress_comparison = pd.DataFrame({

    "Full Sample": [
        corr_matrix.loc["SPY", asset]
        for asset in comparison_assets
    ],

    "Normal Periods": [
        normal_corr_matrix.loc["SPY", asset]
        for asset in comparison_assets
    ],

    "Stress Periods": [
        stress_corr_matrix.loc["SPY", asset]
        for asset in comparison_assets
    ]

},
index=comparison_assets)


stress_comparison["Stress Change"] = (
    stress_comparison["Stress Periods"]
    - stress_comparison["Normal Periods"]
)

print("\nSPY Correlation Comparison:")
print(stress_comparison.round(3))

stress_comparison[
    ["Normal Periods", "Stress Periods"]
].plot(
    kind="bar",
    figsize=(10, 6)
)

plt.axhline(y=0, linewidth=1, linestyle="--")

plt.ylim(-1, 1)

plt.title("SPY Correlations: Normal vs Stress Periods")

plt.xlabel("Asset")
plt.ylabel("Correlation")

plt.xticks(rotation=0)

plt.grid(axis="y",alpha=0.2)
plt.tight_layout()
#plt.show()

relationship_summary = []

for i in range(len(corr_matrix.columns)):
    for j in range(i+1,len(corr_matrix.columns)):
        asset_1 = corr_matrix.columns[i]
        asset_2 = corr_matrix.columns[j]

        full_corr = corr_matrix.iloc[i, j]

        annual_cov = annual_cov_matrix.iloc[i, j]

        rolling_pair_corr = (
            returns[asset_1]
            .rolling(window=60)
            .corr(returns[asset_2])
        )

        min_rolling_corr = rolling_pair_corr.min()

        max_rolling_corr = rolling_pair_corr.max()

        rolling_corr_range = (
            max_rolling_corr
            - min_rolling_corr
        )

        relationship_summary.append(
            {
                "Asset 1": asset_1,
                "Asset 2": asset_2,
                "Full Sample Correlation": full_corr,
                "Annualized Covariance": annual_cov,
                "Min 60D Correlation": min_rolling_corr,
                "Max 60D Correlation": max_rolling_corr,
                "60D Correlation Range": rolling_corr_range
            }
        )


relationship_summary_df = pd.DataFrame(
    relationship_summary
)


relationship_summary_df = (
    relationship_summary_df
    .sort_values(
        by="Full Sample Correlation"
    )
    .reset_index(drop=True)
)

print("\nCross-Asset Relationship Summary:")
print(relationship_summary_df.round(3))

n = len(spy_tlt)

spy_tlt_corr = corr_matrix.loc["SPY", "TLT"]
t_statistic = (spy_tlt_corr * np.sqrt(n-2)) / np.sqrt(1-spy_tlt_corr**2)
deg_of_freedom = n-2

print("\nSPY-TLT Correlation Significance Test")
print("Number of Observations:",n)
print("Correlation:", round(spy_tlt_corr,4))
print("T-Statistic:", round(t_statistic, 4))
print("Degrees of Freedom:", deg_of_freedom)

p_value = 2 * stats.t.sf(abs(t_statistic), df = deg_of_freedom)
print("P-Value:", p_value)

alpha = 0.05
if p_value < alpha:
    print("Reject the Null Hypothesis")
    print("The correlation is statistically significant.")

else: 
     print("Fail to Reject the Null Hypothesis")
     print("Insufficient evidence of non-zero correlation.")

scipy_corr,scipy_p_value = stats.pearsonr(spy_returns, tlt_returns)

print("\nSciPy Pearson Correlation Test:")
print("Correlation:", scipy_corr)
print("P-Value:", scipy_p_value)
print("Correlation Difference:", abs(spy_tlt_corr - scipy_corr))
print("P-Value Difference:",abs(p_value - scipy_p_value))

significance_results = []

for i in range(len(returns.columns)):

    for j in range(i + 1, len(returns.columns)):

        asset_1 = returns.columns[i]

        asset_2 = returns.columns[j]

        pair_corr, pair_p_value = stats.pearsonr(
            returns[asset_1],
            returns[asset_2]
        )

        significance_results.append(
            {
                "Asset 1": asset_1,
                "Asset 2": asset_2,
                "Correlation": pair_corr,
                "P-Value": pair_p_value,
                "Significant": pair_p_value < alpha
            }
        )

significance_df = pd.DataFrame(
    significance_results
)

significance_df = significance_df.sort_values(
    by="P-Value"
).reset_index(drop=True)

print("\nPairwise Correlation Significance Results:")

print(significance_df.to_string(index=False))

confidence_level = 0.95
fisher_z = np.arctanh(spy_tlt_corr)
standard_error = 1/ np.sqrt(n-3)
print("\nFisher Z-Transformation:")
print("Original Correlation:", spy_tlt_corr)
print("Fisher Z:", fisher_z)
print("Standard Error:", standard_error)

ci_alpha = 1- confidence_level
critical_value = stats.norm.ppf(1-ci_alpha/2)
print("\nConfidence Interval Critical Value:",critical_value)

z_lower = (fisher_z - critical_value * standard_error)
z_upper = (fisher_z + critical_value * standard_error)
corr_lower = np.tanh(z_lower)
corr_upper = np.tanh(z_upper)
confidence_width = corr_upper - corr_lower

print("\nSPY-TLT 95% Confidence Interval:")
print("Lower Bound:", round(corr_lower, 6))
print("Estimated Correlation:", round(spy_tlt_corr, 6))
print("Upper Bound:", round(corr_upper, 6))
print("Confidence Interval Width:", round(confidence_width, 6))

significance_df["Fisher Z"] = np.arctanh(significance_df["Correlation"])
significance_df["Standard Error"] = (1/np.sqrt(n-3))
significance_df["CI Lower"] = np.tanh(significance_df["Fisher Z"]
                                      - critical_value * significance_df["Standard Error"])

significance_df["CI Upper"] = np.tanh(significance_df["Fisher Z"]+ critical_value
    * significance_df["Standard Error"])

significance_df["CI Width"] = (significance_df["CI Upper"]- significance_df["CI Lower"])

significance_df["CI Excludes Zero"] = (
    (significance_df["CI Lower"] > 0)
    |
    (significance_df["CI Upper"] < 0)
)

print("\nPairwise Correlation Confidence Intervals:")

print(
    significance_df[
        [
            "Asset 1",
            "Asset 2",
            "Correlation",
            "P-Value",
            "CI Lower",
            "CI Upper",
            "CI Width",
            "CI Excludes Zero"
        ]
    ].to_string(index=False)
)

distribution_results = []
for asset in returns.columns:
    asset_returns = returns[asset]
    skewness = stats.skew(asset_returns,bias=False)

    excess_kurtosis = stats.kurtosis(asset_returns,fisher = True, bias = False)
    jb_stat, jb_pvalue = stats.jarque_bera(asset_returns)
    distribution_results.append({"Assets": asset, "Skewness":skewness, 
                                "Excess Kurtosis": excess_kurtosis,  "JB Statistic": jb_stat, 
                                "JB P-Value": jb_pvalue})

distribution_df = pd.DataFrame(distribution_results)
print("\nDistributional Diagnostics:\n",distribution_df.to_string(index=False))

fig, axes = plt.subplots(2,3,figsize = (15,9))
axes = axes.flatten()
for i, asset in enumerate(returns.columns):
    stats.probplot(returns[asset],dist ="norm", plot = axes[i])
    axes[i].grid(alpha = 0.2)
    axes[i].set_title(f"{asset}")
    
fig.delaxes(axes[-1])
fig.suptitle("Cross Asset Return Distribution Diagnostics",fontsize = 16)
plt.tight_layout()
#plt.show()

stationarity_results = []
stationarity_alpha = 0.05
for asset in returns.columns:

    asset_returns = returns[asset]
    adf_result = adfuller(asset_returns,regression="c",autolag="AIC")
    adf_stat = adf_result[0]
    adf_pvalue = adf_result[1]
    adf_lags = adf_result[2]

    kpss_result = kpss(asset_returns, regression="c", nlags="auto")

    kpss_stat = kpss_result[0]
    kpss_pvalue = kpss_result[1]
    kpss_lags = kpss_result[2]

    stationarity_results.append(
        {
            "Asset": asset,
            "ADF Statistic": adf_stat,
            "ADF P-Value": adf_pvalue,
            "ADF Lags": adf_lags,
            "KPSS Statistic": kpss_stat,
            "KPSS P-Value": kpss_pvalue,
            "KPSS Lags": kpss_lags
        }
    )

stationarity_df = pd.DataFrame(stationarity_results)
print("\nCross-Asset Stationarity Diagnostics:\n",stationarity_df.to_string(index=False))

def interpret_stationarity(adf_pvalue, kpss_pvalue):

    if (adf_pvalue < stationarity_alpha
        and
        kpss_pvalue >= stationarity_alpha):
        return "Consistent with Stationarity"
    elif (adf_pvalue >= stationarity_alpha
        and
        kpss_pvalue < stationarity_alpha):
        return "Consistent with Nonstationarity"
    elif (adf_pvalue < stationarity_alpha
        and
        kpss_pvalue < stationarity_alpha):
        return "Conflicting Evidence"
    else:
        return "Inconclusive"

stationarity_df["Conclusion"] = (stationarity_df.apply(
        lambda row: interpret_stationarity(
            row["ADF P-Value"],row["KPSS P-Value"]),axis=1))

print("\nFinal Stationarity Results:\n",stationarity_df.to_string(index=False))    

autocorrelation_results = []
selected_lags = [1, 5, 10, 20, 60]
for asset in returns.columns:
    asset_acf = acf(returns[asset], nlags=max(selected_lags), adjusted=False,fft=True)

    result = {"Asset": asset}
    for lag in selected_lags:
        result[f"ACF Lag {lag}"] = (asset_acf[lag])    
    autocorrelation_results.append(result)

autocorrelation_df = pd.DataFrame(autocorrelation_results)
print("\nCross-Asset Autocorrelation Results:\n",
      autocorrelation_df.round(4).to_string(index=False))

fig, axes = plt.subplots(
    2, 3,
    figsize=(15, 9)
)

axes = axes.flatten()
for i, asset in enumerate(returns.columns):
    plot_acf(
        returns[asset],
        lags=60,
        zero=False,
        alpha=0.05,
        ax=axes[i])
    
    axes[i].set_title(f"{asset}")
    axes[i].set_xlabel("Lags")
    axes[i].set_ylabel("Autocorrelation")
    axes[i].set_ylim(-0.15, 0.15)
    axes[i].grid(alpha=0.2)

fig.delaxes(axes[-1])
fig.suptitle("Cross Asset Return Autocorrelation Functions",fontsize=16)
plt.tight_layout(rect=[0, 0, 1, 0.95],w_pad=3.0,h_pad=2.0)
#plt.show()

serial_dependence_results = []

test_lags = [5, 10, 20, 60]

serial_alpha = 0.05

for asset in returns.columns:

    lb_result = acorr_ljungbox(
        returns[asset],
        lags=test_lags,
        return_df=True
    )

    for lag in test_lags:

        test_stat = lb_result.loc[
            lag, "lb_stat"
        ]

        test_pvalue = lb_result.loc[
            lag, "lb_pvalue"
        ]

        serial_dependence_results.append(
            {
                "Asset": asset,
                "Lag": lag,
                "LB Statistic": test_stat,
                "LB P-Value": test_pvalue,
                "Reject H0": (
                    test_pvalue < serial_alpha
                )
            }
        )

serial_dependence_df = pd.DataFrame(serial_dependence_results)
print("\nCross-Asset Serial Dependence Diagnostics:\n",serial_dependence_df.to_string(index=False))

serial_dependence_summary = (serial_dependence_df.pivot(
        index="Asset",
        columns="Lag",
        values="LB P-Value"))

print("\nLjung-Box P-Value Summary:\n",serial_dependence_summary.round(6))

influence_results = []

influence_series_dict = {}

for i in range(len(returns.columns)):

    for j in range(i + 1, len(returns.columns)):

        asset_1 = returns.columns[i]
        asset_2 = returns.columns[j]
        x = returns[asset_1]
        y = returns[asset_2]
        u = (x - x.mean()) / x.std(ddof=0)

        v = (y - y.mean()) / y.std(ddof=0)

        pair_corr = corr_matrix.loc[asset_1, asset_2]

        influence = (u * v - (pair_corr / 2)* (u**2 + v**2))

        pair_name = f"{asset_1}-{asset_2}"
        influence_series_dict[pair_name] = influence

        pair_acf = acf(
            influence,
            nlags=60,
            adjusted=False,
            fft=True
        )

        pair_lb = acorr_ljungbox(
            influence,
            lags=[5, 10, 20, 60],
            return_df=True
        )

        influence_results.append(
            {
                "Asset 1": asset_1,
                "Asset 2": asset_2,
                "Correlation": pair_corr,
                "Influence ACF Lag 1": pair_acf[1],
                "LB P-Value Lag 5": pair_lb.loc[5, "lb_pvalue"],
                "LB P-Value Lag 10": pair_lb.loc[10, "lb_pvalue"],
                "LB P-Value Lag 20": pair_lb.loc[20, "lb_pvalue"],
                "LB P-Value Lag 60": pair_lb.loc[60, "lb_pvalue"]
            }
        )

influence_df = pd.DataFrame(influence_results)
print("\nCross-Asset Correlation Influence Diagnostics:\n",influence_df.to_string(index=False))


volatility_results = []
volatility_lags = [1, 5, 10, 20]
for asset in returns.columns:
    asset_returns = returns[asset]
    squared_acf = acf(
        (asset_returns - asset_returns.mean())**2,
        nlags=max(volatility_lags),
        adjusted=False,
        fft=True)

    result = {"Asset": asset}
    for lag in volatility_lags:
        result[f"Squared ACF Lag {lag}"] = (squared_acf[lag])
        
    volatility_results.append(result)
volatility_df = pd.DataFrame(volatility_results)
print("\nSquared Return Autocorrelation:\n",volatility_df.round(6).to_string(index=False))


from statsmodels.stats.diagnostic import het_arch

arch_lags = [5, 20]
for lag in arch_lags:
    arch_statistics = []
    arch_pvalues = []
    for asset in volatility_df["Asset"]:
        asset_returns = returns[asset]
        lm_stat, lm_pvalue, f_stat, f_pvalue = (
            het_arch(
                asset_returns - asset_returns.mean(),
                nlags=lag,
                ddof=0
            )
        )
        arch_statistics.append(lm_stat)
        arch_pvalues.append(lm_pvalue)

    volatility_df[f"ARCH LM Lag {lag}"] = (arch_statistics)
    volatility_df[f"ARCH P-Value Lag {lag}"] = (arch_pvalues)

print("\nConditional Heteroskedasticity Diagnostics:\n"
      ,volatility_df.to_string(index=False))


rolling_window = 60
ewma_lambda = 0.94
asset_names = returns.columns.tolist()
n_assets = len(asset_names)
n_total = len(returns)
train_end = int(n_total * 0.60)
validation_end = int(n_total * 0.80)

model_returns = returns * 100
train_returns = model_returns.iloc[:train_end].copy()
validation_returns = model_returns.iloc[
    train_end:validation_end].copy()

test_returns = model_returns.iloc[
    validation_end:].copy()

print("\nStage 11: Research Sample")
print("Training Observations:", len(train_returns))
print("Validation Observations:", len(validation_returns))
print("Reserved Test Observations:", len(test_returns))
print("\nTraining Period:\n",train_returns.index[0],
       train_returns.index[-1])

print("\nValidation Period:\n",validation_returns.index[0],
       validation_returns.index[-1])

print("\nReserved Test Period:")
print(test_returns.index[0], test_returns.index[-1])


training_mean = train_returns.mean()
train_innovations = train_returns - training_mean
validation_innovations = (
    validation_returns - training_mean)

train_array = train_innovations.to_numpy()
validation_array = validation_innovations.to_numpy()


historical_covariance = (
    train_array.T @ train_array
) / len(train_array)

print("\nTraining Historical Covariance Matrix:")
print(
    pd.DataFrame(
        historical_covariance,
        index=asset_names,
        columns=asset_names
    ).round(6))


garch_parameters = []
standardized_residuals = pd.DataFrame(
    index=train_returns.index)

garch_models = {}
last_conditional_variance = []
for asset in asset_names:
    model = arch_model(
        train_innovations[asset],
        mean="Zero",
        vol="GARCH",
        p=1,
        o=0,
        q=1,
        dist="normal",
        rescale=False
    )

    fitted_model = model.fit(disp="off")
    if fitted_model.convergence_flag != 0:
        raise RuntimeError(
            f"GARCH estimation failed for {asset}")

    garch_models[asset] = fitted_model
    omega = fitted_model.params["omega"]
    garch_alpha = fitted_model.params["alpha[1]"]
    garch_beta = fitted_model.params["beta[1]"]
    persistence = garch_alpha + garch_beta
    garch_parameters.append(
        {
            "Asset": asset,
            "Omega": omega,
            "Alpha": garch_alpha,
            "Beta": garch_beta,
            "Persistence": persistence,
            "AIC": fitted_model.aic,
            "BIC": fitted_model.bic
        }
    )

    standardized_residuals[asset] = (
        fitted_model.std_resid)

    last_variance = (
        fitted_model.conditional_volatility.iloc[-1]**2)

    last_conditional_variance.append(last_variance)

garch_df = pd.DataFrame(garch_parameters).set_index("Asset")

print("\nEstimated GARCH Parameters:")
print(garch_df.round(6))
if (garch_df["Persistence"] >= 1).any():

    print(
        "\nWarning: At least one GARCH model has "
        "persistence at or above unity.")


omega_vector = garch_df.loc[
    asset_names, "Omega"
].to_numpy()

alpha_vector = garch_df.loc[
    asset_names, "Alpha"
].to_numpy()

beta_vector = garch_df.loc[
    asset_names, "Beta"
].to_numpy()

last_conditional_variance = np.array(
    last_conditional_variance
)

z_train = standardized_residuals.to_numpy()


def covariance_to_correlation(matrix):

    standard_deviations = np.sqrt(
        np.diag(matrix)
    )

    denominator = np.outer(
        standard_deviations,
        standard_deviations
    )

    return matrix / denominator


Q_bar = (z_train.T @ z_train) / len(z_train)

ccc_correlation = covariance_to_correlation(Q_bar)

print("\nCCC-GARCH Conditional Correlation Matrix:")
print(
    pd.DataFrame(
        ccc_correlation,
        index=asset_names,
        columns=asset_names
    ).round(4))


def dcc_likelihood(parameters, z, Q_bar):
    dcc_alpha, dcc_beta = parameters
    if (
        dcc_alpha < 0
        or dcc_beta < 0
        or dcc_alpha + dcc_beta >= 1):

        return 1e10

    Q = Q_bar.copy()
    likelihood = 0.0
    for t in range(len(z)):
        R = covariance_to_correlation(Q)
        sign, log_determinant = (
            np.linalg.slogdet(R)
)
        if sign <= 0:
            return 1e10
        z_t = z[t]
        quadratic_term = (z_t @ np.linalg.solve(R, z_t))
        likelihood += 0.5 * (
            log_determinant
            + quadratic_term)

        Q = (
            (1 - dcc_alpha - dcc_beta) * Q_bar
            + dcc_alpha * np.outer(z_t, z_t)
            + dcc_beta * Q)

    return likelihood / len(z)


dcc_constraints = [
    {"type": "ineq",
    "fun": lambda p: 0.999 - p[0] - p[1]}]

dcc_bounds = [(0.0, 0.999),(0.0, 0.999)]

initial_values = [
    [0.02, 0.95],
    [0.05, 0.90],
    [0.10, 0.80]]

successful_optimizations = []
for initial_value in initial_values:
    optimization = minimize(
        dcc_likelihood,
        x0=initial_value,
        args=(z_train, Q_bar),
        method="SLSQP",
        bounds=dcc_bounds,
        constraints=dcc_constraints,
        options={
            "maxiter": 500,
            "ftol": 1e-9
        })

    if (
        optimization.success
        and optimization.x.sum() <= 0.9990001
        and np.isfinite(optimization.fun)):

        successful_optimizations.append(
            optimization)

if not successful_optimizations:
    raise RuntimeError(
        "DCC optimization did not converge.")

dcc_optimization = min(
    successful_optimizations,
    key=lambda result: result.fun)

dcc_alpha, dcc_beta = dcc_optimization.x
print("\nEstimated DCC Parameters:")
print("DCC Alpha:", dcc_alpha)
print("DCC Beta:", dcc_beta)
print(
    "DCC Persistence:",
    dcc_alpha + dcc_beta)
print(
    "Optimization Convergence:",
    dcc_optimization.success)

initial_ewma_data = train_array[:rolling_window]
ewma_covariance = (
    initial_ewma_data.T @ initial_ewma_data
) / rolling_window

for innovation in train_array[rolling_window:]:

    ewma_covariance = (
        ewma_lambda * ewma_covariance
        + (1 - ewma_lambda)
        * np.outer(innovation, innovation))


last_training_innovation = train_array[-1]
conditional_variance = (
    omega_vector
    + alpha_vector * last_training_innovation**2
    + beta_vector * last_conditional_variance)

Q = Q_bar.copy()
for z_t in z_train:
    Q = (
        (1 - dcc_alpha - dcc_beta) * Q_bar
        + dcc_alpha * np.outer(z_t, z_t)
        + dcc_beta * Q)


model_names = [
    "Historical",
    "Rolling",
    "EWMA",
    "CCC-GARCH",
    "DCC-GARCH"]

covariance_forecasts = {
    model: []
    for model in model_names}

historical_innovations = train_array.copy()
dcc_correlation_forecasts = []
for t in range(len(validation_array)):
    historical_H = historical_covariance.copy()

    rolling_data = historical_innovations[
        -rolling_window:]

    rolling_H = (
        rolling_data.T @ rolling_data
    ) / len(rolling_data)

    ewma_H = ewma_covariance.copy()

    conditional_std = np.sqrt(conditional_variance)
    D = np.diag(
        conditional_std)

    ccc_H = (D @ ccc_correlation @ D)

    R = covariance_to_correlation(Q)
    dcc_H = D @ R @ D

    covariance_forecasts["Historical"].append(historical_H)
    covariance_forecasts["Rolling"].append(rolling_H)
    covariance_forecasts["EWMA"].append(ewma_H)
    covariance_forecasts["CCC-GARCH"].append(ccc_H)
    covariance_forecasts["DCC-GARCH"].append(dcc_H)

    dcc_correlation_forecasts.append(R.copy())

    innovation_t = validation_array[t]
    z_t = (innovation_t / conditional_std)


    ewma_covariance = (
        ewma_lambda * ewma_covariance
        + (1 - ewma_lambda)
        * np.outer(innovation_t, innovation_t)
    )

    conditional_variance = (
        omega_vector
        + alpha_vector * innovation_t**2
        + beta_vector * conditional_variance)


    Q = (
        (1 - dcc_alpha - dcc_beta) * Q_bar
        + dcc_alpha * np.outer(z_t, z_t)
        + dcc_beta * Q)

    historical_innovations = np.vstack(
        [
            historical_innovations,
            innovation_t
        ])


for model in model_names:

    covariance_forecasts[model] = np.array(
        covariance_forecasts[model])

dcc_correlation_forecasts = np.array(
    dcc_correlation_forecasts)


model_comparison_results = []
volatility_comparison_results = []
for model in model_names:
    covariance_loss = []
    qlike_losses = []
    positive_definite_count = 0
    for t, H in enumerate(
        covariance_forecasts[model]):
        innovation_t = validation_array[t]

        try:

            np.linalg.cholesky(H)

            positive_definite_count += 1

        except np.linalg.LinAlgError:

            raise ValueError(
                f"Invalid covariance matrix: {model}, "
                f"{validation_returns.index[t]}"
            )


        sign, log_determinant = (
            np.linalg.slogdet(H))

        gaussian_loss = (
            log_determinant
            + innovation_t
            @ np.linalg.solve(H, innovation_t))

        covariance_loss.append(gaussian_loss)
        variance_forecast = np.diag(H)
        qlike = (
            np.log(variance_forecast)
            + innovation_t**2 / variance_forecast)

        qlike_losses.append(qlike)

    qlike_losses = np.array(qlike_losses)
    model_comparison_results.append(
        {
            "Model": model,
            "Mean Gaussian Loss": np.mean(
                covariance_loss
            ),
            "Mean QLIKE Loss": np.mean(
                qlike_losses
            ),
            "Positive Definite Forecasts":
                positive_definite_count,
            "Total Forecasts":
                len(validation_array)
        }
    )

    asset_qlike = qlike_losses.mean(axis=0)

    for i, asset in enumerate(asset_names):

        volatility_comparison_results.append(
            {
                "Model": model,
                "Asset": asset,
                "QLIKE Loss": asset_qlike[i]
            }
        )


model_comparison_df = pd.DataFrame(
    model_comparison_results)

model_comparison_df = (
    model_comparison_df
    .sort_values("Mean Gaussian Loss")
    .reset_index(drop=True))

print("\nCovariance Forecast Model Comparison:")
print(
    model_comparison_df.round(6).to_string(
        index=False))

volatility_comparison_df = pd.DataFrame(
    volatility_comparison_results)

volatility_scorecard = (
    volatility_comparison_df.pivot(
        index="Asset",
        columns="Model",
        values="QLIKE Loss"))

print("\nIndividual Asset Volatility Forecast Comparison:\n",
      volatility_scorecard.round(6))
print("\nLowest QLIKE Loss Model for Each Asset:\n",
      volatility_scorecard.idxmin(axis=1))

best_covariance_model = (
    model_comparison_df.iloc[0]["Model"])

best_volatility_model = (
    model_comparison_df
    .sort_values("Mean QLIKE Loss")
    .iloc[0]["Model"])

print("\nStage 11 Preliminary Model Selection:")
print("Best Covariance Model:",best_covariance_model)
print("Best Volatility Model:",best_volatility_model)
print("\nFinal test sample remains reserved.")

plt.figure(figsize=(10, 6))
plt.barh(
    model_comparison_df["Model"],
    model_comparison_df["Mean Gaussian Loss"],
    color="steelblue")
plt.gca().invert_yaxis()
plt.xlabel("Mean Gaussian Covariance Loss")
plt.title("Covariance Forecast Accuracy")
plt.grid(axis="x",alpha=0.2)
plt.tight_layout()
plt.show()