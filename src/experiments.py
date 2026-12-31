## Module for running experiments and writing results into csv files ##

## Importing needed packages ## 

import matplotlib.pyplot as plt
import numpy as np
import scipy 
import tqdm
import pandas as pd
from pathlib import Path
import time
import csv


from estimators import crude_monte_carlo, antithetic_variates, control_variates, stratified_sampling, stratified_sampling_optimal


RESULT_KEY_COLUMNS = ['seed', 'n', 'C', 'R']
master_seed = 17
ss = np.random.SeedSequence(master_seed)
child_seeds = ss.spawn(10)  # Spawns 10 independent RNG states
child_seeds_30 = ss.spawn(30)  # Spawns 30 independent RNG states

def deduplicate_results(results):
    """Keep only the latest row for each estimator run configuration."""

    key_columns = RESULT_KEY_COLUMNS.copy()

    if 'm' in results.columns and 'm' not in key_columns:
        key_columns.append('m')

    missing_columns = set(key_columns) - set(results.columns)
    
    if missing_columns:
        raise ValueError(f"Result data is missing key columns: {sorted(missing_columns)}")

    return results.drop_duplicates(subset=key_columns, keep='last')



def experiments_setting():
    """ 
    Setup of experiment files for different estimators.
    """

    columns = ['seed', 'n', 'C', 'R', 'estimate', 'est_variance', 'SE', 'lower_ci', 'upper_ci', 'runtime']
    columns_m_test = ['seed', 'n', 'C', 'R', 'm', 'estimate', 'est_variance', 'SE', 'lower_ci', 'upper_ci', 'runtime']

    filenames = [
        'crude_mc.csv',
        'antithetic_mc.csv',
        'control_mc.csv',
        'stratified_mc.csv',
        'stratified_optimal_mc.csv',
        'stratified_mc_m_test.csv',
        'stratified_optimal_mc_m_test.csv'
    ]

    for filename in filenames:
        if filename in ['stratified_mc_m_test.csv', 'stratified_optimal_mc_m_test.csv']:
            col_names = columns_m_test
        else:
            col_names = columns

        path = Path(f'results/{filename}')

        if not path.exists():
            pd.DataFrame(columns=col_names).to_csv(
                path, index=False
            )
        else:
            results = pd.read_csv(path)
            deduplicated = deduplicate_results(results)
            if len(deduplicated) != len(results):
                deduplicated.to_csv(path, index=False)

    print("Setup finished. Experiment files are ready for use.")


def append_result(filename, result):
    """Append a result while replacing any row with the same run key."""
    path = Path(f'results/{filename}.csv')
    path.parent.mkdir(parents=True, exist_ok=True)

    new_result = pd.DataFrame([result])
    if path.exists():
        results = pd.concat([pd.read_csv(path), new_result], ignore_index=True)
    else:
        results = new_result

    deduplicate_results(results).to_csv(path, index=False)

def experiment_round(S0, K, r, sigma, T, C, n, R, seed):
    """
    Conducts one round of experiments for 5 estimators. 
    """

    if n == 1: 
        estimators = { 
            'crude_mc' : crude_monte_carlo,
            'antithetic_mc' : antithetic_variates,
            'control_mc' : control_variates,
            'stratified_mc' : stratified_sampling,
            'stratified_optimal_mc' : stratified_sampling_optimal
        }

    else: 
        estimators = { 
            'crude_mc' : crude_monte_carlo,
            'stratified_mc' : stratified_sampling,
            'stratified_optimal_mc' : stratified_sampling_optimal
        }

    print(f'Starting round of experiment for parameters: S0 = {S0}, K = {K}, r = {r}, sigma = {sigma}, T = {T}, C = {C}, n = {n}, R = {R} and seed of RNG = {seed}')    
    
    for filename, estimator in estimators.items(): 
        start = time.perf_counter()
        estimate_price, est_variance, prices = estimator(S0 = S0, K = K, C=C, r=r, sigma=sigma, T=T, n=n, R=R, seed=seed)
        runtime = time.perf_counter() - start

        result = {
            'seed': seed,
            'n': n,
            'C': C,
            'R': R,
            'estimate': estimate_price,
            'est_variance': est_variance,
            'SE' : np.sqrt(est_variance),
            'lower_ci' : estimate_price - scipy.stats.norm.ppf(0.975) * np.sqrt(est_variance), # 95% confidence interval for estimated payoff
            'upper_ci' : estimate_price + scipy.stats.norm.ppf(0.975) * np.sqrt(est_variance), 
            'runtime': runtime
        }

        append_result(filename, result)

def strata_number_experiment(S0, K, r, sigma, T, C, n, R, seed):
    """
    Conducts one round of experiments for stratified sampling and stratified sampling with optimal allocation for different numbers of strata.
    """

    stratas = [10, 50, 100, 200, 500]

    print(f'Starting round of experiment for parameters: S0 = {S0}, K = {K}, r = {r}, sigma = {sigma}, T = {T}, C = {C}, n = {n}, R = {R} and seed of RNG = {seed}')    
    
    for filename in ['stratified_mc_m_test', 'stratified_optimal_mc_m_test']:
        for m in stratas:
            start = time.perf_counter()
            if filename == 'stratified_mc_m_test':
                estimate_price, est_variance, prices = stratified_sampling(S0=S0, K=K, C=C, r=r, sigma=sigma, T=T, n=n, R=R, seed=seed, m=m)
            else:
                estimate_price, est_variance, prices = stratified_sampling_optimal(S0=S0, K=K, C=C, r=r, sigma=sigma, T=T, n=n, R=R, seed=seed, m=m)
            runtime = time.perf_counter() - start

            result = {
                'seed': seed,
                'n': n,
                'C': C,
                'R': R,
                'm': m,
                'estimate': estimate_price,
                'est_variance': est_variance,
                'SE' : np.sqrt(est_variance),
                'lower_ci' : estimate_price - scipy.stats.norm.ppf(0.975) * np.sqrt(est_variance), # 95% confidence interval for estimated payoff
                'upper_ci' : estimate_price + scipy.stats.norm.ppf(0.975) * np.sqrt(est_variance), 
                'runtime': runtime
            }

            with open(f"results/{filename}.csv", "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f, delimiter=",") 
                writer.writerow(result.values())


if __name__ == "__main__":

    experiments_setting()

    # for i, child_seed in enumerate(child_seeds):

    #     seed = int(child_seed.generate_state(1)[0])

    #     # Experiment for C = np.inf (no barrier), different values of n and R = 1000 production replications 

    #     for n in range(1, 1000, 100):
    #         experiment_round(S0 = 100, K = 100, r = 0.05, sigma = 0.125, T = 1, C = np.inf, n = n, R = 1000, seed=seed)

    #     # Experiment for C = 110 (low barrier), different values of n and R = 1000 production replications 

    #     for n in range(1, 1000, 100):
    #         experiment_round(S0 = 100, K = 100, r = 0.05, sigma = 0.125, T = 1, C = 110, n = n, R = 1000, seed=seed)

    #     # Experiment for C = 140 (high barrier), different values of n and R = 1000 production replications 

    #     for n in range(1, 1000, 100):
    #         experiment_round(S0 = 100, K = 100, r = 0.05, sigma = 0.125, T = 1, C = 140, n = n, R = 1000, seed=seed)

    #     # Experiment for C = np.inf, n = 1 and different R - production replication
        
    #     for C in [np.inf, 140, 110]:
    #         experiment_round(S0 = 100, K = 100, r = 0.05, sigma = 0.125, T = 1, C = C, n = 1, R = 1000, seed=seed)

    #     for R in [5000, 10000, 100000, 1000000]:
    #         experiment_round(S0 = 100, K = 100, r = 0.05, sigma = 0.125, T = 1, C = np.inf, n = 1, R = R, seed=seed)


    # for n in range(100, 1000, 200):
    #     experiment_round(S0 = 100, K = 100, r = 0.05, sigma = 0.125, T = 1, C = np.inf, n = n, R = 10000, seed=17)
    #     experiment_round(S0 = 100, K = 100, r = 0.05, sigma = 0.125, T = 1, C = 120, n = n, R = 10000, seed=17)
    #     experiment_round(S0 = 100, K = 100, r = 0.05, sigma = 0.125, T = 1, C = 180, n = n, R = 10000, seed=17)

    # strata_number_experiment(S0 = 100, K = 100, r = 0.05, sigma = 0.125, T = 1, C = np.inf, n = 1, R = 10000, seed=17)
    # strata_number_experiment(S0 = 100, K = 100, r = 0.05, sigma = 0.125, T = 1, C = np.inf, n = 10, R = 10000, seed=17)
    # strata_number_experiment(S0 = 100, K = 100, r = 0.05, sigma = 0.125, T = 1, C = np.inf, n = 100, R = 10000, seed=17)

    # for i, child_seed in enumerate(child_seeds_30):
        
    #     seed = int(child_seed.generate_state(1)[0])

    #     experiment_round(S0 = 100, K = 100, r = 0.05, sigma = 0.125, T = 1, C = np.inf, n = 1, R = 1000, seed=seed)
    #     experiment_round(S0 = 100, K = 100, r = 0.05, sigma = 0.125, T = 1, C = 110, n = 1, R = 1000, seed=seed)
    #     experiment_round(S0 = 100, K = 100, r = 0.05, sigma = 0.125, T = 1, C = 140, n = 1, R = 1000, seed=seed)
    #     experiment_round(S0 = 100, K = 100, r = 0.05, sigma = 0.125, T = 1, C = np.inf, n = 1, R = 10000, seed=seed)
    #     experiment_round(S0 = 100, K = 100, r = 0.05, sigma = 0.125, T = 1, C = np.inf, n = 1, R = 10000, seed=seed)
    #     experiment_round(S0 = 100, K = 100, r = 0.05, sigma = 0.125, T = 1, C = 110, n = 1, R = 10000, seed=seed)
    #     experiment_round(S0 = 100, K = 100, r = 0.05, sigma = 0.125, T = 1, C = 140, n = 1, R = 10000, seed=seed)

    # for R in [5000, 10000, 100000, 1000000]:
        # experiment_round(S0 = 100, K = 100, r = 0.05, sigma = 0.125, T = 1, C = 110, n = 1, R = R, seed=17)
        # experiment_round(S0 = 100, K = 100, r = 0.05, sigma = 0.125, T = 1, C = 140, n = 1, R = R, seed=17)
    
    experiment_round(S0 = 100, K = 100, r = 0.05, sigma = 0.125, T = 1, C = np.inf, n = 1000, R = 1000, seed=17)

    print("Conducting experiments completed.")



