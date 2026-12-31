## Module for visualization ##

## Importing needed packages ## 
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
from functions import black_scholes_price


def estimator_comparison_plot(estimators, sim_seed):
    """
    Generates a plot comparing the estimated option price and absolute error of each estimator as a function of R for n=1 and C=inf.
    """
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
    plt.close(fig)

def estimator_scatter_plot(estimators, fixed_n=1, fixed_R=1000, barrier=np.inf, sim_seed=None):
    """
    Scatter plot of estimated option values for all estimators.

    Each point represents one seed for the fixed n, R and barrier configuration.
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    rng = np.random.default_rng(17)
    means = []

    if fixed_n == 1: 
        estimators = {
            "Crude MC" : estimators["Crude MC"],
            "Antithetic MC" : estimators["Antithetic MC"],
            "Control MC" : estimators["Control MC"],
            "Stratified Proportional" : estimators["Stratified Proportional"],
            "Stratified Optimal" : estimators["Stratified Optimal"]
        }
    else:
        estimators = {
            "Crude MC" : estimators["Crude MC"],
            "Stratified Proportional" : estimators["Stratified Proportional"],
            "Stratified Optimal" : estimators["Stratified Optimal"]
        }

    for position, (name, est) in enumerate(estimators.items(), start=1):
        mask = (est["n"] == fixed_n) & (est["R"] == fixed_R)
        if np.isinf(barrier):
            mask &= np.isinf(est["C"])
        else:
            mask &= (est["C"] == barrier)
        if sim_seed is not None:
            mask &= (est["seed"] == sim_seed)

        selected = est.loc[mask, ["seed", "estimate"]].drop_duplicates(
            subset=["seed"], keep="last"
        )
        if selected.empty:
            continue

        values = selected["estimate"].to_numpy(dtype=float)
        jitter = rng.uniform(-0.12, 0.12, size=len(values))
        ax.scatter(
            position + jitter,
            values,
            s=35,
            alpha=0.7,
            edgecolors="white",
            linewidths=0.4,
            label=name,
        )
        mean_value = np.mean(values)
        means.append(mean_value)
        ax.scatter(
            position,
            mean_value,
            marker="D",
            s=70,
            color="black",
            zorder=4,
            label="Średnia estymatora" if len(means) == 1 else None,
        )

    if len(means) == 0:
        raise ValueError(
            f"No estimator results for n={fixed_n}, R={fixed_R}, C={barrier}. "
            "Run the corresponding experiments first."
        )

    positions = np.arange(1, len(estimators) + 1)
    ax.set_xticks(positions)
    ax.set_xticklabels(list(estimators.keys()), rotation=20, ha="right")

    if np.isinf(barrier):
        ax.axhline(
            y=black_scholes_value,
            color="red",
            linestyle="--",
            linewidth=1.5,
            label="Black-Scholes",
        )

    barrier_label = "∞" if np.isposinf(barrier) else f"{barrier:g}"
    seed_suffix = f", seed={sim_seed}" if sim_seed is not None else ""
    ax.set_title(
        f"Rozrzut estymowanych wartości opcji\n"
        f"C={barrier_label}, n={fixed_n}, R={fixed_R}{seed_suffix}"
    )
    ax.set_ylabel("Estymowana cena opcji")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(title="Metoda / średnia", loc="best")
    fig.tight_layout()

    output_path = BASE_DIR / "plots" / (
        f"estimator_scatter_n{fixed_n}_R{fixed_R}_"
        f"C{'inf' if np.isposinf(barrier) else f'{barrier:g}'}.png"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

def variance_comparison_plot(estimators, sim_seed):
    """
    Generates a plot showing the estimated variance of each estimator as a function of R for n=1 and C=inf.
    """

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
    plt.close(fig)

def price_vs_n_plot(estimators, fixed_R, sim_seed):
    """
    Generates a plot showing the estimated option price as a function of n for each estimator, for
    a fixed R and seed.
    """
    n_barrier_data = crude_mc_data.loc[
        (crude_mc_data["R"] == fixed_R) & (crude_mc_data["seed"] == sim_seed)
    ]
    finite_barriers = sorted(
        n_barrier_data.loc[
            np.isfinite(n_barrier_data["C"]) & (n_barrier_data["C"] != 110),
            "C",
        ].unique(),
        reverse=True,
    )
    n_barriers = [np.inf, *finite_barriers]
    n_estimators = {}
    for name, est in estimators.items():
        selected = est.loc[
            (est["R"] == fixed_R)
            & (est["seed"] == sim_seed)
            & est["C"].isin(n_barriers)
        ]
        if all(
            selected.loc[selected["C"] == barrier, "n"].nunique() > 1
            for barrier in n_barriers
        ):
            n_estimators[name] = est

    if not n_estimators:
        raise ValueError("No estimators have results for multiple n values at each C.")

    columns = 2 if len(n_barriers) == 4 else min(3, len(n_barriers))
    rows = int(np.ceil(len(n_barriers) / columns))
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(6 * columns, 5 * rows),
        squeeze=False,
    )
    axes = axes.ravel()
    for barrier, ax in zip(n_barriers, axes):
        for name, est in n_estimators.items():
            selected = est.loc[
                (est["R"] == fixed_R)
                & (est["seed"] == sim_seed)
                & (est["C"] == barrier)
            ].sort_values("n")
            if selected["n"].nunique() <= 1:
                raise ValueError(f"Missing n-series results for {name} at C={barrier}.")

            line, = ax.plot(
                selected["n"], selected["estimate"], marker="o", label=name
            )
            ax.fill_between(
                selected["n"],
                selected["lower_ci"],
                selected["upper_ci"],
                color=line.get_color(),
                alpha=0.15,
                linewidth=0,
            )

        if np.isposinf(barrier):
            ax.axhline(
                y=black_scholes_value,
                color="black",
                linestyle="--",
                linewidth=1.5,
                label="Black-Scholes",
            )

        barrier_label = "∞" if np.isposinf(barrier) else f"{barrier:g}"
        ax.set_title(f"C = {barrier_label}")
        ax.set_xlabel("Liczba kroków n")
        ax.legend(title="Metoda")
        ax.grid(True)

    for ax in axes[len(n_barriers):]:
        ax.set_visible(False)

    axes[0].set_ylabel("Estymowana cena opcji")
    fig.suptitle(
        f"Estymowana cena opcji w zależności od liczby kroków n (R={fixed_R})"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    output_path = BASE_DIR / "plots" / f"price_vs_n_by_4C_pl_{sim_seed}_{fixed_R}.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

def variance_reduction_plot(estimators, fixed_n, fixed_R, sim_seed):
    """
    Generates a plot showing the variance reduction of each estimator relative to crude Monte Carlo for a fixed n and R.
    """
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
    plt.close(fig)

def strata_number_comparison_plot(estimators, fixed_R, fixed_n, sim_seed):
    """
    Generates a plot showing the estimated option price that is a function of the number of strata for each estimator, for a fixed R and seed.
    """

    fig, ax = plt.subplots(1, 1, figsize=(15, 5))
    for name, est in estimators.items():
        selected = est.loc[
             (est["n"] == fixed_n) & (est["C"] == np.inf) & (est["seed"] == sim_seed) & (est["R"] == fixed_R)
                ].sort_values("m")
        if selected.empty:
            raise ValueError(f"No data available for {name} with n={fixed_n}, C=inf, seed={sim_seed}, R={fixed_R}.")
        
        x = selected["m"].to_numpy()
        vals = selected["estimate"].to_numpy()
        line, = ax.plot(x, vals, label = name, marker="o", linestyle="-")
        ax.fill_between(
                    x,
                    selected["lower_ci"],
                    selected["upper_ci"],
                    color=line.get_color(),
                    alpha=0.15,
                    linewidth=0,
                )
    if fixed_n == 1:
        ax.axhline(
            y=black_scholes_value, color='red', linestyle='--', linewidth=1.5, label='Black-Scholes')
    ax.set_title(f"Porównanie wartości estymowanej dla różnej liczby strata (n={fixed_n}, R={fixed_R})")
    ax.set_xlabel("Liczba warstw (strata)")
    ax.set_ylabel("Estymowana cena opcji")
    ax.legend()
    ax.grid(True, alpha=0.3)
    output_path = BASE_DIR / "plots" / f"strata_number_comparison_{sim_seed}_{fixed_R}_{fixed_n}.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

def runtime_analysis_plot(estimators, fixed_n, fixed_R, sim_seed, barrier= None, option="R"):
    """
    Generates a plot showing the runtime of each estimator 
    as a function of R for a fixed n and seed.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    if option=="R":
        xcol = "R"
        title_suffix = f"n={fixed_n}"
        xlabel = "Liczba symulacji (R)"
        skip_estimators = set()
    elif option=="n":
        xcol = "n"
        title_suffix = f"R={fixed_R}"
        xlabel = "Liczba kroków (n)"
        skip_estimators = {"Control MC", "Antithetic MC"}
    elif option=="m":
        xcol = "m"
        title_suffix = f"n={fixed_n}, R={fixed_R}"
        xlabel = "Liczba warstw (m)"
        skip_estimators = set()
    else:
        raise ValueError("Invalid option. Must be 'R', 'n' or 'm'.")


    for name, est in estimators.items():
        if name in skip_estimators:
            continue

        mask = (est["seed"] == sim_seed)
        if option == "R":
            mask &= (est["n"] == fixed_n)
        elif option == "n":
            mask &= (est["R"] == fixed_R)
        elif option == "m":
            mask &= (est["n"] == fixed_n) & (est["R"] == fixed_R)

        if barrier is not None:
            if np.isinf(barrier):
                mask &= np.isinf(est["C"])
            else:
                mask &= (est["C"] == barrier)
        selected = est.loc[mask]
        if selected.empty:
            continue

        grouped = (
            selected.groupby(xcol, as_index=False)
            .agg({"runtime": "mean"})
            .sort_values(xcol))

        ax.plot(grouped[xcol], grouped["runtime"], marker="o", label=name)
    
    barrier_note = f" (C = {barrier})" if barrier is not None else ""
    ax.set_title(f"Czas wykonania estymatorów MC dla {title_suffix}{barrier_note}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Czas wykonania (sekundy)")
    ax.set_xscale("log")
    ax.legend()
    ax.grid(True, which="both")
    fig.tight_layout()

    if option == "R":
        suffix = f"n{fixed_n}"
    elif option == "n":
        suffix = f"R{fixed_R}"
    else:
        suffix = f"m_n{fixed_n}_R{fixed_R}_C{barrier if barrier is not None else "inf"}"
    output_path = BASE_DIR / "plots" / f"runtime_analysis_{sim_seed}_{suffix}.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

if __name__ == "__main__":

    # Preparation for plotting 

    sim_seed = 17
    fixed_n = 1
    fixed_R = 10000

    # Loading data 

    BASE_DIR = Path(__file__).resolve().parent.parent
    control_mc_data = pd.read_csv(BASE_DIR / "results" / "control_mc.csv")
    antithetic_mc_data = pd.read_csv(BASE_DIR / "results" / "antithetic_mc.csv")
    crude_mc_data = pd.read_csv(BASE_DIR / "results" / "crude_mc.csv")
    stratified_mc_data = pd.read_csv(BASE_DIR / "results" / "stratified_mc.csv")
    stratified_optimal_mc_data = pd.read_csv(BASE_DIR / "results" / "stratified_optimal_mc.csv")
    stratified_mc_data_m_test = pd.read_csv(BASE_DIR / "results" / "stratified_mc_m_test.csv")
    stratified_optimal_mc_data_m_test = pd.read_csv(BASE_DIR / "results" / "stratified_optimal_mc_m_test.csv")
    
    print("Data loaded.")

    estimators = {
            "Crude MC" : crude_mc_data,
            "Antithetic MC" : antithetic_mc_data,
            "Control MC" : control_mc_data,
            "Stratified Proportional" : stratified_mc_data,
            "Stratified Optimal" : stratified_optimal_mc_data
    }

    stratified_estimators = {
        "Stratified Proportional" : stratified_mc_data_m_test, 
        "Stratified Optimal" : stratified_optimal_mc_data_m_test
    }

    # Computing reference value from Black-Scholes formula for comparison

    black_scholes_value = black_scholes_price(S0 = 100, K = 100, r = 0.05, sigma = 0.125, T = 1)

    # Plotting 

    #price_vs_n_plot(estimators, fixed_R=fixed_R, sim_seed=sim_seed)
    #variance_reduction_plot(estimators, fixed_n=1, fixed_R=10000, sim_seed=941373886)
    #variance_comparison_plot(estimators, sim_seed=sim_seed)
    #estimator_comparison_plot(estimators, sim_seed=sim_seed)
    #strata_number_comparison_plot(stratified_estimators, fixed_R=fixed_R, fixed_n=fixed_n, sim_seed=sim_seed)
    #estimator_scatter_plot(estimators, fixed_n=1, fixed_R=1000, barrier=np.inf)
    #runtime_analysis_plot(estimators, fixed_n=fixed_n, sim_seed=sim_seed, fixed_R=None, option="R")
    #runtime_analysis_plot(estimators, fixed_n=None, sim_seed=sim_seed, fixed_R=fixed_R, option="n")
    #runtime_analysis_plot({"Stratified Optimal": stratified_optimal_mc_data_m_test}, fixed_n=fixed_n, fixed_R=fixed_R, sim_seed=sim_seed, barrier=np.inf, option="m")
    #runtime_analysis_plot(estimators, fixed_n=1, sim_seed=sim_seed, fixed_R=None, barrier=110, option="R")
    #runtime_analysis_plot(estimators, fixed_n=1, sim_seed=sim_seed, fixed_R=None, barrier=140, option="R")



