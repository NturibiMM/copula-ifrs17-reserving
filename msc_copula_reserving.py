"""
Appendix III: Project Implementation Script
Copula-Based Claims Reserving & IFRS 17 Risk Adjustment Modeling
(Motor Private & Motor Commercial Run-Off Triangles, 2018-2024)

"""

# %%
import chainladder as cl
import pandas as pd
import numpy as np
from copulae import (
    GumbelCopula,
    ClaytonCopula,
    GaussianCopula,
    FrankCopula,
    StudentCopula,
)
from scipy import stats
from scipy.stats import pearsonr, kendalltau
import matplotlib.pyplot as plt
import seaborn as sns

# %%
# 1. Define the Raw Cumulative Data
data_private = {
    2018: [832211, 988082, 1025346, 1078866, 1095334, 1100863, 1113427],
    2019: [1020216, 1143845, 1233720, 1269532, 1303731, 1336799, None],
    2020: [852457, 1051705, 1111595, 1153038, 1181592, None, None],
    2021: [1067190, 1241605, 1295749, 1368950, None, None, None],
    2022: [1279411, 1518694, 1596860, None, None, None, None],
    2023: [1388957, 1703339, None, None, None, None, None],
    2024: [1802133, None, None, None, None, None, None],
}

data_commercial = {
    2018: [636735, 891431, 956340, 1044584, 1081287, 1109152, 1117522],
    2019: [757499, 918154, 1003419, 1084514, 1142693, 1162662, None],
    2020: [573931, 818575, 914900, 1011422, 1071535, None, None],
    2021: [685113, 899250, 1032690, 1119886, None, None, None],
    2022: [798939, 1061559, 1196071, None, None, None, None],
    2023: [789805, 1101644, None, None, None, None, None],
    2024: [1034527, None, None, None, None, None, None],
}


def create_cl_triangle(data_dict, line_name):
    """
    Helper function to convert raw dictionary data into a chainladder Triangle.
    """
    rows = []
    for origin_year, values in data_dict.items():
        for dev_lag, val in enumerate(values):
            if val is not None:
                # FIX: Create explicit Timestamps for both Origin and Evaluation
                origin_date = pd.Timestamp(f"{origin_year}-01-01")
                # Evaluation Date: End of the year corresponding to the lag
                # Lag 0 is end of 2018, Lag 1 is end of 2019, etc.
                eval_year = origin_year + dev_lag
                eval_date = pd.Timestamp(f"{eval_year}-12-31")
                rows.append([origin_date, eval_date, val, line_name])

    # Create DataFrame
    df = pd.DataFrame(
        rows, columns=["Origin", "Evaluation", "Cumulative_Value", "Line"]
    )

    # Convert to chainladder Triangle
    # We now pass 'Evaluation' (a date) instead of a lag number.
    # The library will calculate the age automatically.
    triangle = cl.Triangle(
        df,
        origin="Origin",
        development="Evaluation",
        columns="Cumulative_Value",
        index="Line",
        cumulative=True,
    )
    return triangle


# 2. Create the Triangle Objects
tri_private = create_cl_triangle(data_private, "Motor Private")
tri_commercial = create_cl_triangle(data_commercial, "Motor Commercial")

# 3. Convert to Incremental for Copula Fitting
pauto_incr = tri_private.cum_to_incr()
cauto_incr = tri_commercial.cum_to_incr()

print("--- SUMMARY: MOTOR PRIVATE (INCREMENTAL) ---")
print(pauto_incr)
print("\n--- SUMMARY: MOTOR COMMERCIAL (INCREMENTAL) ---")
print(cauto_incr)


# %%
# FIX: Extract Data using Position (Index 0) instead of Labels
# Note: chainladder Triangle.values has 4D shape (index, column, origin, development)
priv_lag0 = pauto_incr.values[0, 0, :, 0]
comm_lag0 = cauto_incr.values[0, 0, :, 0]

# Ensure they are clean 1D arrays
priv_lag0 = np.array(priv_lag0).flatten()
comm_lag0 = np.array(comm_lag0).flatten()

# Define the years for the x-axis
years = [2018, 2019, 2020, 2021, 2022, 2023, 2024]

# 1. Generate Time Series Trend
plt.figure(figsize=(10, 6))
plt.plot(
    years, priv_lag0, marker="o", label="Motor Private", linewidth=2, color="blue"
)
plt.plot(
    years, comm_lag0, marker="s", label="Motor Commercial", linewidth=2, color="orange"
)

plt.title("Incremental Paid Losses at Development Lag 0 (2018-2024)")
plt.xlabel("Accident Year")
plt.ylabel("Incremental Amount")
plt.grid(True, linestyle="--", alpha=0.7)
plt.legend()
plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# 2. Generate Scatter Plot & Correlation
# ---------------------------------------------------------
# We need to flatten the WHOLE triangle to compare all points, not just Lag 0.
# We extract the values and flatten them into a long list of numbers.
flat_priv = pauto_incr.values.flatten()
flat_comm = cauto_incr.values.flatten()

# Remove NaNs (Empty future cells) so Pearson/Kendall don't crash
mask = ~np.isnan(flat_priv) & ~np.isnan(flat_comm)
clean_priv = flat_priv[mask]
clean_comm = flat_comm[mask]

# Calculate Correlations
pearson_corr, p_value = pearsonr(clean_priv, clean_comm)
kendall_corr, k_p_value = kendalltau(clean_priv, clean_comm)

print("--- CORRELATION RESULTS FOR SECTION 4.2.3 ---")
print(f"Pearson Correlation: {pearson_corr:.4f}")
print(f"Kendall's Tau:       {kendall_corr:.4f}")

# Plot Scatter
plt.figure(figsize=(8, 8))
sns.regplot(x=clean_priv, y=clean_comm, ci=None, line_kws={"color": "red"})
plt.title(
    f"Scatter Plot of Incremental Losses\n(Pearson Correlation = {pearson_corr:.2f})"
)
plt.xlabel("Motor Private Incremental Loss")
plt.ylabel("Motor Commercial Incremental Loss")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()


# %%
# Marginal Distribution Fitting — Motor Commercial (Cauto)
def get_marginal_fit_summary(incr_triangle):
    # CRITICAL FIX: Flatten to 1D array and remove NaNs/Zeros
    # .values converts Triangle/DataFrame to numpy array
    # .flatten() makes it 1D
    raw_data = incr_triangle.values.flatten()
    data = raw_data[~np.isnan(raw_data) & (raw_data > 0)]

    candidates = [stats.gamma, stats.lognorm, stats.weibull_min, stats.expon]
    fit_results = []

    for dist in candidates:
        # Fit the distribution to the cleaned data
        params = dist.fit(data)

        # Calculate log-likelihood
        arg = params[:-2]
        loc = params[-2]
        scale = params[-1]
        log_lik = dist.logpdf(data, *arg, loc=loc, scale=scale).sum()

        # Calculate AIC and BIC
        k = len(params)
        n = len(data)
        aic = 2 * k - 2 * log_lik
        bic = k * np.log(n) - 2 * log_lik

        fit_results.append(
            {
                "Distribution": dist.name,
                "AIC": aic,
                "BIC": bic,
                "Params": params,
            }
        )

    results_df = pd.DataFrame(fit_results).sort_values(by="BIC")
    return results_df


# Motor Commercial marginal fit
results_cauto = get_marginal_fit_summary(cauto_incr)
print(results_cauto)

# %%
results_cauto_df = pd.DataFrame(results_cauto).sort_values(by="AIC")
print(results_cauto_df)

# %%
# Motor Private marginal fit (Pauto)
results_pauto = get_marginal_fit_summary(pauto_incr)
print(results_pauto)

# %%
results_pauto_df = pd.DataFrame(results_pauto).sort_values(by="AIC")
print(results_pauto_df)

# %%
# Returns a dataframe sorted by BIC (best at top)
results_cauto = get_marginal_fit_summary(cauto_incr)
results_pauto = get_marginal_fit_summary(pauto_incr)

# Extract the "Winning" Row
best_row_cauto = results_cauto.iloc[0]
best_row_pauto = results_pauto.iloc[0]

# Get the Parameters
best_params_cauto = best_row_cauto["Params"]
best_params_pauto = best_row_pauto["Params"]

# Get the Distribution Object
dist_map = {
    "gamma": stats.gamma,
    "lognorm": stats.lognorm,
    "weibull_min": stats.weibull_min,
    "expon": stats.expon,
}

best_dist_cauto = dist_map[best_row_cauto["Distribution"]]
best_dist_pauto = dist_map[best_row_pauto["Distribution"]]

# VERIFICATION
print(f"Best fit for C.Auto: {best_dist_cauto.name} with params {best_params_cauto}")
print(f"Best fit for P.Auto: {best_dist_pauto.name} with params {best_params_pauto}")


# %%
# Q-Q Plots for Best-Fit Marginal Distributions
# Motor Commercial: Gamma
params_comm_gamma = (0.7433403695656964, 8369.999999999998, 355000.3524675765)

# Motor Private: Weibull Min
params_priv_weibull = (0.5479441720315243, 5528.999999999999, 257875.2505501867)


# 2. Prepare Data (Flatten and Clean)
def get_clean_data(incremental_df):
    data = incremental_df.values.flatten()
    return data[~np.isnan(data) & (data > 0)]


data_priv = get_clean_data(pauto_incr)
data_comm = get_clean_data(cauto_incr)

# 3. Create the Plots
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Plot 1: Motor Private (Weibull)
stats.probplot(
    data_priv, dist=stats.weibull_min, sparams=params_priv_weibull, plot=axes[0]
)
axes[0].set_title(
    "Motor Private vs. Weibull Distribution\n(AIC Best Fit)", fontsize=12
)
axes[0].get_lines()[0].set_markerfacecolor("blue")
axes[0].get_lines()[0].set_markersize(6.0)
axes[0].get_lines()[1].set_linewidth(2.0)  # The red regression line
axes[0].grid(True, linestyle="--", alpha=0.6)

# Plot 2: Motor Commercial (Gamma)
stats.probplot(
    data_comm, dist=stats.gamma, sparams=params_comm_gamma, plot=axes[1]
)
axes[1].set_title(
    "Motor Commercial vs. Gamma Distribution\n(AIC Best Fit)", fontsize=12
)
axes[1].get_lines()[0].set_markerfacecolor("orange")
axes[1].get_lines()[0].set_markersize(6.0)
axes[1].get_lines()[1].set_linewidth(2.0)
axes[1].grid(True, linestyle="--", alpha=0.6)

# Final Formatting
plt.tight_layout()
plt.show()


# %%
# DATA PREPARATION (PIT) FOR COPULA WORKINGS
def prepare_copula_data_fixed(triangle_a, dist_a_obj, triangle_b, dist_b_obj):
    """
    Fits specific marginals to two triangles and transforms them
    into Uniform [0, 1] data for copula modeling.
    """
    # 1. FLATTEN AND ALIGN DATA
    # Ensure we are comparing the exact same cells in both triangles.
    raw_a = triangle_a.values.flatten()
    raw_b = triangle_b.values.flatten()

    # Keep only indices where BOTH triangles have valid positive data
    mask = (~np.isnan(raw_a)) & (raw_a > 0) & (~np.isnan(raw_b)) & (raw_b > 0)

    clean_a = raw_a[mask]
    clean_b = raw_b[mask]

    print(f"Data Alignment: {len(clean_a)} paired observations found.")

    # FIT MARGINALS TO GET PARAMETERS
    # Fit Weibull to Triangle A
    params_a = dist_a_obj.fit(clean_a)
    print(f"Fitted {dist_a_obj.name} to Triangle A. Params: {params_a}")

    # Fit Gamma to Triangle B
    params_b = dist_b_obj.fit(clean_b)
    print(f"Fitted {dist_b_obj.name} to Triangle B. Params: {params_b}")

    # APPLY PROBABILITY INTEGRAL TRANSFORM (PIT)
    # Convert raw claims -> Uniform (0, 1) using the fitted CDFs
    u = dist_a_obj.cdf(clean_a, *params_a[:-2], loc=params_a[-2], scale=params_a[-1])
    v = dist_b_obj.cdf(clean_b, *params_b[:-2], loc=params_b[-2], scale=params_b[-1])

    # Combine into an (N, 2) matrix
    data_uniform = np.column_stack([u, v])

    # Return the uniform data AND the fitted parameters
    return data_uniform, params_a, params_b


# COPULA FITTING & SELECTION
def select_best_copula(data_uniform):
    """
    Fits candidate copulas to uniform data and selects the best one via AIC.
    """
    candidates = {
        "Gaussian": GaussianCopula(dim=2),
        "Clayton": ClaytonCopula(dim=2),
        "Gumbel": GumbelCopula(dim=2),
        "Frank": FrankCopula(dim=2),
        "Student": StudentCopula(dim=2),
    }

    results = []

    print(f"Fitting copulas on {len(data_uniform)} paired observations...")
    for name, model in candidates.items():
        try:
            # Fit the model
            model.fit(data_uniform)

            # Extract Fit Statistics
            log_lik = model.log_lik(data_uniform)

            # Handle cases where params is a single float vs a list/array
            params = model.params
            if isinstance(params, (float, int, np.number)):
                k = 1
            else:
                k = len(params)

            aic = 2 * k - 2 * log_lik

            results.append(
                {
                    "Copula": name,
                    "AIC": aic,
                    "LogLik": log_lik,
                    "Parameter": params,
                    "Model_Object": model,
                }
            )

            print(f"Success: {name} (AIC: {aic:.2f})")
        except Exception as e:
            print(f"Error fitting {name}: {e}")

    if not results:
        raise ValueError("No copulas could be fitted to the data.")

    # Create Summary DataFrame
    summary_df = pd.DataFrame(results).sort_values(by="AIC")

    # Identify the winner
    best_model_row = summary_df.iloc[0]
    best_copula_obj = best_model_row["Model_Object"]

    return summary_df, best_copula_obj


# MAIN EXECUTION BLOCK
dist_pauto = stats.weibull_min
dist_cauto = stats.gamma

# Run Data Prep
u_v_data, params_pauto, params_cauto = prepare_copula_data_fixed(
    triangle_a=pauto_incr,
    dist_a_obj=dist_pauto,
    triangle_b=cauto_incr,
    dist_b_obj=dist_cauto,
)

# Run Copula Selection
copula_results, best_copula_model = select_best_copula(u_v_data)

# Output Results
print("\n--- COPULA SELECTION RESULTS ---")
print(copula_results[["Copula", "AIC", "Parameter"]])
print(f"\nSELECTED MODEL: {best_copula_model.name}")

# Visualize the dependency structure
plt.figure(figsize=(6, 6))
plt.scatter(u_v_data[:, 0], u_v_data[:, 1], alpha=0.5)
plt.title(
    f"Dependency Structure (Data transformed to U, V)\nBest Fit: {best_copula_model.name}"
)
plt.xlabel("P.Auto (Uniform Scale)")
plt.ylabel("C.Auto (Uniform Scale)")
plt.show()


# %%
def simulate_reserves(
    best_copula,
    params_a,
    dist_a_obj,
    params_b,
    dist_b_obj,
    n_simulations=10000,
    future_cells_count=10,
):
    """
    Simulates total reserves by generating correlated future claims.
    future_cells_count: The number of empty cells in the lower triangle.
    """
    print(f"Starting Monte Carlo Simulation ({n_simulations} scenarios)...")

    # We simulate 'future_cells_count' pairs for EACH simulation scenario
    total_draws = n_simulations * future_cells_count

    # 1. GENERATE CORRELATED UNIFORMS FROM COPULA
    synth_data = best_copula.random(total_draws)
    u_vec = synth_data[:, 0]
    v_vec = synth_data[:, 1]

    # 2. INVERSE TRANSFORM (Uniform -> Monetary Amounts) using PPF
    # Line A (Weibull)
    sim_claims_a = dist_a_obj.ppf(
        u_vec, *params_a[:-2], loc=params_a[-2], scale=params_a[-1]
    )
    # Line B (Gamma)
    sim_claims_b = dist_b_obj.ppf(
        v_vec, *params_b[:-2], loc=params_b[-2], scale=params_b[-1]
    )

    # 3. AGGREGATE PER SCENARIO
    sim_matrix_a = sim_claims_a.reshape(n_simulations, future_cells_count)
    sim_matrix_b = sim_claims_b.reshape(n_simulations, future_cells_count)

    total_reserves_a = sim_matrix_a.sum(axis=1)
    total_reserves_b = sim_matrix_b.sum(axis=1)

    return total_reserves_a, total_reserves_b


# --- EXECUTION ---
# Estimate number of future cells
n_future_cells = 55

# Run the Copula Simulation
copula_res_a, copula_res_b = simulate_reserves(
    best_copula=best_copula_model,
    params_a=params_pauto,
    dist_a_obj=dist_pauto,
    params_b=params_cauto,
    dist_b_obj=dist_cauto,
    future_cells_count=n_future_cells,
)

# Run an "Independent" Simulation (for comparison)
# Shuffle B results to break the correlation with A
independent_res_b = np.random.permutation(copula_res_b)
independent_total = copula_res_a + independent_res_b
copula_total = copula_res_a + copula_res_b


# --- ANALYSIS & METRICS ---
def calculate_metrics(data, name):
    mean = np.mean(data)
    var_995 = np.percentile(data, 99.5)  # Value at Risk (Solvency II standard)
    return mean, var_995


mean_cop, var_cop = calculate_metrics(copula_total, "Copula")
mean_ind, var_ind = calculate_metrics(independent_total, "Independent")

print("--- RESULTS COMPARISON (Total Reserve A + B) ---")
print(f"Copula Mean:      ${mean_cop:,.0f} | VaR (99.5%): ${var_cop:,.0f}")
print(f"Independent Mean: ${mean_ind:,.0f} | VaR (99.5%): ${var_ind:,.0f}")
print(
    f"Diversification Penalty: ${var_cop - var_ind:,.0f} "
    "(Positive means Copula is more conservative)"
)


# %%
plt.figure(figsize=(10, 6))

# Plot Density of Total Reserves
sns.kdeplot(
    independent_total,
    label="Assumption of Independence",
    fill=True,
    color="green",
    alpha=0.3,
)
sns.kdeplot(
    copula_total,
    label="Copula Modeled (Dependent)",
    fill=True,
    color="red",
    alpha=0.3,
)

# Add VaR Lines
plt.axvline(var_ind, color="green", linestyle="--", label="VaR 99.5% (Indep)")
plt.axvline(var_cop, color="red", linestyle="--", label="VaR 99.5% (Copula)")

plt.title("Impact of Tail Dependence on Aggregate Reserves")
plt.xlabel("Total Reserve Amount ($)")
plt.ylabel("Probability Density")
plt.legend()
plt.show()


# %%
# 2. Define IFRS 17 Confidence Levels
percentiles = [75, 85, 90, 95, 99.5]
results = []

for p in percentiles:
    # A. Calculate VaR (Value at Risk) at percentile p
    var_indep = np.percentile(independent_total, p)
    var_dep = np.percentile(copula_total, p)

    # B. Calculate Risk Adjustment (RA) = VaR_p - Mean (BEL)
    # Note: Simplified "Value at Risk" approach to RA.
    mean_val = np.mean(copula_total)  # Mean is same for both
    ra_indep = var_indep - mean_val
    ra_dep = var_dep - mean_val

    # C. Calculate the "Impact of Dependence"
    impact = ra_dep - ra_indep
    pct_change = (impact / ra_indep) * 100

    results.append(
        {
            "Confidence Level": f"{p}%",
            "Indep RA": ra_indep,
            "Copula RA": ra_dep,
            "Impact (Add-on)": impact,
            "% Increase": pct_change,
        }
    )

# 3. Display Results
df_ifrs = pd.DataFrame(results)
print("--- IFRS 17 RISK ADJUSTMENT ANALYSIS ---")
print(f"Best Estimate Liability (BEL / Mean): {np.mean(copula_total):,.0f}")
print(df_ifrs)


# %%
# ---------------------------------------------------------
# 1. Setup Base Parameters (Recalled from previous steps)
# ---------------------------------------------------------
# Marginals (preserved as in original Appendix III)
params_priv = (0.74334037, 8369.999999, 355000.352467)
params_comm = (0.54794417, 5528.999999, 257875.250550)

# Base Copula Param (Gumbel Theta)
theta_base = 6.8446753
tau_base = 1 - 1 / theta_base

# Define Scenarios
scenarios = {
    "Base Case": theta_base,
    "Low Correlation (-10%)": theta_base * 0.9,
    "High Correlation (+10%)": theta_base * 1.1,
}

n_simulations = 10000
np.random.seed(42)

results = []

print("--- SENSITIVITY ANALYSIS (Target: 90% Risk Adjustment) ---")

# ---------------------------------------------------------
# 2. Run Simulation Loop for Each Scenario
# ---------------------------------------------------------
for name, theta in scenarios.items():
    # Convert Gumbel Theta -> Gaussian Rho proxy for stability
    # Formula: Rho = sin(tau * pi / 2)
    tau = 1 - 1 / theta
    rho_proxy = np.sin(tau * np.pi / 2)

    # Clip rho to avoid errors if it goes > 1
    rho_proxy = min(rho_proxy, 0.999)

    # A. Generate Correlated Uniforms
    mean = [0, 0]
    cov = [[1, rho_proxy], [rho_proxy, 1]]
    mv_norm = np.random.multivariate_normal(mean, cov, n_simulations)
    u_sim = stats.norm.cdf(mv_norm[:, 0])
    v_sim = stats.norm.cdf(mv_norm[:, 1])

    # B. Inverse Transform to Losses
    loss_priv = stats.gamma.ppf(u_sim, *params_priv)
    loss_comm = stats.weibull_min.ppf(v_sim, *params_comm)
    total_loss = loss_priv + loss_comm

    # C. Calculate Metrics (BEL & RA @ 90%)
    bel = np.mean(total_loss)
    var_90 = np.percentile(total_loss, 90)
    ra_90 = var_90 - bel

    results.append(
        {
            "Scenario": name,
            "Theta": theta,
            "Implied Tau": tau,
            "RA (90%)": ra_90,
        }
    )

# ---------------------------------------------------------
# 3. Process Results
# ---------------------------------------------------------
df_sens = pd.DataFrame(results)

# Calculate % Change relative to Base Case
base_ra = df_sens.loc[df_sens["Scenario"] == "Base Case", "RA (90%)"].values[0]
df_sens["% Change"] = ((df_sens["RA (90%)"] - base_ra) / base_ra) * 100
print(df_sens)
