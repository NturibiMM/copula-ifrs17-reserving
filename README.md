# Copula-Based Claims Reserving & IFRS 17 Risk Adjustment Engine

A quantitative risk modeling framework that quantifies cross-line tail dependence in aggregate insurance reserves and measures its impact on **IFRS 17 Risk Adjustment (RA)** and **Solvency II VaR (99.5%)** capital requirements.

Standard reserving models often aggregate lines of business under an assumption of independence or linear correlation, understating capital requirements during extreme loss events. This project models the joint distribution of **Motor Private** and **Motor Commercial** run-off triangles (2018–2024) using parametric marginal distributions coupled with bivariate copulas to capture non-linear upper-tail dependence.

## Data Source

* **Entity:** APA Insurance Limited (Kenya)
* **Publication:** *Annual Report and 2024 Financial Statements* (Motor Private & Motor Commercial cumulative paid claims development triangles, 2018–2024)
* **Observations:** 28 paired incremental claim cells across 7 accident years and 7 development lags

## Key Quantitative Findings

* **Macro Lockstep:** First-year paid claims contracted simultaneously in 2020 (**-16.4%** Private; **-24.2%** Commercial) before expanding **+116.5%** (Private) and **+62.5%** (Commercial) between 2018 and 2024.
* **Extreme Cross-Line Dependence:** Paired incremental losses exhibit **Pearson's $r = 0.9851$** and **Kendall's $\tau = 0.8730$** ($p < 10^{-15}$).
* **Upper-Tail Co-Crash Risk:** Benchmarking five bivariate copulas (Gaussian, Clayton, Gumbel, Frank, Student-$t$) via Maximum Likelihood and AIC selects the **Gumbel copula** ($\theta \approx 6.845$), implying upper-tail dependence $\lambda_U = 2 - 2^{1/\theta} \approx 89.3\%$.
* **Capital Impact:** 10,000-path Monte Carlo simulation against an independent-lines baseline quantifies the **diversification penalty** across IFRS 17 confidence levels (**75%, 85%, 90%, 95%, and 99.5%**) and stress-tests the 90% RA under $\pm 10\%$ shifts in $\theta$.

## Visual Walkthrough

For the full 5-act risk narrative, diagnostic plots, IFRS 17 Risk Adjustment tables, and $\pm 10\%$ correlation stress test, open the executed notebook:

* [`notebooks/executive_walkthrough.ipynb`](notebooks/executive_walkthrough.ipynb)

## Repository Structure

```text
copula-ifrs17-reserving/
├── msc_copula_reserving.py              # Standalone end-to-end modeling script
├── notebooks/
│   └── executive_walkthrough.ipynb      # 5-act executive narrative & visual walkthrough
├── requirements.txt                     # Pinned Python dependencies
├── .gitignore
└── README.md
```