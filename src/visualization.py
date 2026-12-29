# importing packages 

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

from functions import black_scholes_price

# Loading data 

BASE_DIR = Path(__file__).resolve().parent.parent
control_mc_data = pd.read_csv(BASE_DIR / "results" / "control_mc.csv")
antithetic_mc_data = pd.read_csv(BASE_DIR / "results" / "antithetic_mc.csv")
crude_mc_data = pd.read_csv(BASE_DIR / "results" / "crude_mc.csv")
stratified_mc_data = pd.read_csv(BASE_DIR / "results" / "stratified_mc.csv")
stratified_optimal_mc_data = pd.read_csv(BASE_DIR / "results" / "stratified_optimal_mc.csv")

print("Data loaded.")

# Comparison of estimators for n = 1, C = infinity 

estimators = {
        "Crude MC" : crude_mc_data,
        "Antithetic MC" : antithetic_mc_data,
        "Control MC" : control_mc_data,
        "Stratified Proportional" : stratified_mc_data,
        "Stratified Optimal" : stratified_optimal_mc_data
}

# computing reference value

black_scholes_value = black_scholes_price(S0 = 100, K = 100, r = 0.05, sigma = 0.125, T = 1)

# generating plot 

sim_seed = 17

fig, axes = plt.subplots(1,2,figsize = (15,5))

for name, est in estimators.items():
    selected = est.loc[
        (est["n"] == 1) & (est["C"] == np.inf) & (est["seed"] == sim_seed)
    ].sort_values("R")
    x = selected["R"]
    vals = selected["estimate"]
    diff = np.abs(vals - black_scholes_value)
    line, = axes[0].plot(x, vals, label = name)
    axes[0].fill_between(
        x,
        selected["lower_ci"],
        selected["upper_ci"],
        color=line.get_color(),
        alpha=0.15,
        linewidth=0,
    )
    axes[1].plot(x, diff, label = name)

axes[0].axhline(
    y=black_scholes_value, color='red', linestyle='--', linewidth=1.5, label='Black-Scholes')

axes[0].set_title("Oczekiwana wartość estymowanej wypłaty \n porównanie estymatorów")
axes[0].set_xlabel("Liczba powtórzeń symulacji (R)")
axes[0].set_ylabel("Oczekiwana wartość estymowanej wypłaty")
axes[0].legend()
axes[0].grid(True)
axes[0].ticklabel_format(axis='x', style='plain')
axes[0].set_xscale("log")

axes[1].set_title("Błąd bezwzględny oczekiwanej estymowanej wartości wypłaty \n porównanie estymatorów")
axes[1].set_xlabel("Liczba powtórzeń symulacji (R)")
axes[1].set_ylabel("Błąd bezwzględny")
axes[1].set_xscale("log")
axes[1].legend()
axes[1].grid(True)

output_path = Path(f"plots/comparison_pl_{sim_seed}.png").resolve()
plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.tight_layout()
plt.show()

# Variance comparison for n = 1, C = infinity

fig, ax = plt.subplots(figsize=(8, 5))

for name, est in estimators.items():
    selected = est.loc[
        (est["n"] == 1) & (est["C"] == np.inf) & (est["seed"] == sim_seed)
    ].sort_values("R")
    ax.plot(selected["R"], selected["est_variance"], marker="o", label=name)

ax.set_title("Estymowana wariancja estymatorów MC dla n=1")
ax.set_xlabel("Liczba symulacji (R)")
ax.set_ylabel("Estymowana wariancja estymatora")
ax.set_xscale("log")
ax.set_yscale("log")
ax.legend()
ax.grid(True, which="both")
fig.tight_layout()

output_path = BASE_DIR / "plots" / f"variance_comparison_pl_{sim_seed}.png"
output_path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(output_path, dpi=300, bbox_inches="tight")
plt.show()

# Variance reduction relative to crude Monte Carlo for fixed n and R

fixed_n = 1
fixed_R = 1000
comparison_keys = ["seed", "n", "C", "R"]
condition = (crude_mc_data["n"] == fixed_n) & (crude_mc_data["R"] == fixed_R)
cmc_variances = (
    crude_mc_data.loc[condition, comparison_keys + ["est_variance"]]
    .groupby(comparison_keys, as_index=False)["est_variance"]
    .mean()
    .rename(columns={"est_variance": "cmc_variance"})
)

reductions = []
for name, est in estimators.items():
    if name == "Crude MC":
        continue

    condition = (est["n"] == fixed_n) & (est["R"] == fixed_R)
    method_variances = (
        est.loc[condition, comparison_keys + ["est_variance"]]
        .groupby(comparison_keys, as_index=False)["est_variance"]
        .mean()
        .rename(columns={"est_variance": "method_variance"})
    )
    comparison = cmc_variances.merge(
        method_variances, on=comparison_keys, validate="one_to_one"
    )
    if comparison.empty:
        raise ValueError(f"No matching CMC results for {name}.")
    if (comparison["cmc_variance"] == 0).any():
        raise ValueError("Cannot calculate variance reduction when CMC variance is zero.")

    comparison["variance_reduction_pct"] = (
        1 - comparison["method_variance"] / comparison["cmc_variance"]
    ) * 100
    comparison["estimator"] = name
    reductions.append(comparison[["C", "estimator", "variance_reduction_pct"]])

reduction_data = (
    pd.concat(reductions)
    .groupby(["C", "estimator"])["variance_reduction_pct"]
    .mean()
    .unstack("estimator")
    .sort_index()
)
reduction_data.index = [
    "∞" if np.isposinf(barrier) else f"{barrier:g}"
    for barrier in reduction_data.index
]

fig, ax = plt.subplots(figsize=(12, 6))
reduction_data.plot(kind="bar", ax=ax, width=0.8)
ax.axhline(0, color="black", linewidth=1)
ax.set_title(f"Redukcja wariancji względem CMC (n={fixed_n}, R={fixed_R})")
ax.set_xlabel("Poziom bariery C (∞ = brak bariery)")
ax.set_ylabel("Redukcja wariancji względem CMC (%)")
ax.tick_params(axis="x", labelrotation=0)
ax.legend(title="Estymator", loc="center left", bbox_to_anchor=(1.02, 0.5))
ax.grid(True, axis="y")
ax.set_axisbelow(True)
fig.tight_layout(rect=(0, 0, 0.8, 1))

output_path = BASE_DIR / "plots" / f"variance_reduction_vs_cmc_by_C_pl_{sim_seed}.png"
output_path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(output_path, dpi=300, bbox_inches="tight")
plt.show()

