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

fig, axes = plt.subplots(1,2,figsize = (15,5))

for name, est in estimators.items():
    x = est.loc[(est["n"] == 1) & (est["C"] == np.inf)]['R']
    vals = est.loc[(est["n"] == 1) & (est["C"] == np.inf)]['estimate']
    diff = np.abs(vals - black_scholes_value)
    axes[0].plot(x, vals, label = name)
    axes[1].plot(x, diff, label = name)


axes[0].axhline(
    y=black_scholes_value,
    color='red',
    linestyle='--',
    linewidth=1.5,
    label='Black-Scholes'
)

axes[0].set_title("Estimated expected payoff - estimators comparison")
axes[0].set_xlabel("Number of simulations (R)")
axes[0].set_ylabel("Estimated expected payoff")
axes[0].legend()
axes[0].grid(True)
axes[0].ticklabel_format(axis='x', style='plain')

axes[1].plot(x, diff)
axes[1].set_title("Absolute value error for estimated expected payoff - estimators comparison")
axes[1].set_xlabel("Number of simulations (R)")
axes[1].set_ylabel("Absolute error value")
axes[1].legend()
axes[1].grid(True)
axes[1].ticklabel_format(axis='x', style='plain')

output_path = Path("plots/comparison.png").resolve()
plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.tight_layout()
plt.show()

# 

