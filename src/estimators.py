## Module for estimators functions ##

## Importing needed packages ## 

import matplotlib.pyplot as plt
import numpy as np
import scipy 
import tqdm
import pandas as pd

from functions import brownian_motion, barrier_option_price, black_scholes_price, cholesky_prep

def crude_monte_carlo(S0, K, C, r, sigma, T, n, R, seed = 17):
    """
    Estimates the price of a barrier option using crude Monte Carlo simulation.
    
    Parameters:
    S0 (float): Initial stock price.
    K (float): Strike price of the option.
    C (float): Barrier level of the option.
    r (float): Risk-free interest rate.
    sigma (float): Variance rate of the underlying asset (volatility squared).
    T (float): Time to maturity of the option.
    n (int): Number of time steps in the simulation.
    R (int): Number of simulations.
    seed (int): Seed providing reproducability in RNG. 

    Returns:

    float: Estimated price of the barrier option.
    """
    rng = np.random.default_rng(seed)

    prices = np.zeros(R)

    A = cholesky_prep(n, T)

    for i in tqdm.tqdm(range(R)):
        Z = rng.standard_normal(n)
        B = brownian_motion(Z, n, T, A = A)
        prices[i] = barrier_option_price(S0, K, C, r, sigma, T, n, B)

    mean_price = np.mean(prices)
    est_var = np.var(prices, ddof=1) / R

    return mean_price, est_var, prices

def antithetic_variates(S0, K, C, r, sigma, T, R = 1000, n = 1, seed = 17):
    """
    Estimates the price of a barrier option using antithetic variates method.
    
    Parameters:
    S0 (float): Initial stock price.
    K (float): Strike price of the option.
    C (float): Barrier level of the option.
    r (float): Risk-free interest rate.
    sigma (float): Variance rate of the underlying asset (volatility squared).
    T (float): Time to maturity of the option.
    n (int): Number of time steps in the simulation.
    R (int): Number of simulations.
    seed (int): Seed providing reproducability in RNG. 


    Returns:
    tuple: Estimated price, estimated standard error, and production payoff samples.
        Pilot payoffs are used for the mean and standard error of strata allocated
        zero production samples and are not included in the returned sample array.
    """

    rng = np.random.default_rng(seed)

    prices = np.zeros(R//2)
    payoffs_1 = np.zeros(R//2)
    payoffs_2 = np.zeros(R//2)


    if R % 2 != 0:
        raise ValueError("n should be an even number to distribute the budget!")

    A = cholesky_prep(n, T)

    for i in tqdm.tqdm(range(R//2)):

        Z_1 = rng.standard_normal(n) 
        Z_2 = -Z_1  # Antithetic variates

        B1 = brownian_motion(Z_1, n, T, A = A)
        B2 = brownian_motion(Z_2, n, T, A = A)

        payoff_1 = barrier_option_price(S0, K, C, r, sigma, T, n, B1)
        payoff_2 = barrier_option_price(S0, K, C, r, sigma, T, n, B2)
        payoffs_1[i] = payoff_1
        payoffs_2[i] = payoff_2

        prices[i] = 0.5 * (payoff_1 + payoff_2)

    # Correlation between antithetic payoffs 

    rho = np.corrcoef(payoffs_1, payoffs_2)[0, 1]

    all_payoffs = np.concatenate((payoffs_1, payoffs_2))
    crude_variance = np.var(all_payoffs, ddof=1) / R


    mean_price = np.mean(prices)
    est_var = np.var(prices) / (R / 2)
    est_var_theoretical = crude_variance * (1 + rho)


    return mean_price, est_var_theoretical, prices

def control_variates(S0, K, C, r, sigma, T, R = 1000, n = 1, seed = 17):
    """
    Estimates the price of a barrier option using control variates method.
    
    Parameters:
    S0 (float): Initial stock price.
    K (float): Strike price of the option.
    C (float): Barrier level of the option.
    r (float): Risk-free interest rate.
    sigma (float): Variance rate of the underlying asset (volatility squared).
    T (float): Time to maturity of the option.
    n (int): Number of time steps in the simulation.
    R (int): Number of simulations.
    seed (int): Seed providing reproducability in RNG. 

    Returns:
    float: Estimated price of the barrier option.
    """
    rng = np.random.default_rng(seed)
    prices = np.zeros(R) 
    control_prices = np.zeros(R)

    A = cholesky_prep(n, T)

    for i in tqdm.tqdm(range(R)):
        Z = rng.standard_normal(n)
        B = brownian_motion(Z, n, T, A = A)
        prices[i] = barrier_option_price(S0, K, C, r, sigma, T, n, B)
        control_prices[i] = B[-1] # Control variate

    # Calculate the covariance and variance

    cov = np.cov(prices, control_prices)[0,1]
    var = np.var(control_prices, ddof=1)
    c_optimal = cov / var

    # Adjust the prices using the control variate
    adjusted_prices = prices - c_optimal * control_prices

    # Calculate estimator variance

    rho = np.corrcoef(prices, control_prices)[0, 1]
    crude_variance = np.var(prices, ddof=1) / R
    est_var_theoretical = crude_variance * (1 - rho**2)

    mean_price = np.mean(adjusted_prices)
    # est_var = np.var(adjusted_prices, ddof=1) / R

    return mean_price, est_var_theoretical, adjusted_prices

def stratified_sampling(S0, K, C, r, sigma, T, n = 1, m = 10, R=1000, seed = 17):
    """
    Estimates the price of a barrier option using stratified proportional sampling method.
    
    Parameters:
    S0 (float): Initial stock price.
    K (float): Strike price of the option.
    C (float): Barrier level of the option.
    r (float): Risk-free interest rate.
    sigma (float): Variance rate of the underlying asset (volatility squared).
    T (float): Time to maturity of the option.
    n (int): Number of time steps in the simulation.
    R (int): Number of simulations.
    m (int): Number of strata for stratified sampling.
    seed (int): Seed providing reproducability in RNG. 

    Returns:
    float: Estimated price of the barrier option.
    """
    rng = np.random.default_rng(seed)

    prices = np.zeros(R)

    dt = T / n # Time increment
    timepoints = np.linspace(dt, T, n) # Time points
    sigma_matrix = np.zeros((n, n)) # Covariance matrix
    for i in range(n):
        for j in range(n):
            sigma_matrix[i, j] = min(timepoints[i], timepoints[j]) # Covariance structure
    
    A = scipy.linalg.cholesky(sigma_matrix, lower=True) # Cholesky decomposition

    if R % m != 0:
        raise ValueError("R must be divisible by number of strata to distribute proportionally.")

    # Sample distribution in each stratum
 
    R_i = R // m

    if R_i < 2:
        raise ValueError("At least two samples per stratum are required.")
    stratum_vars = np.zeros(m)

    for i in range(1, m + 1):
        for j in range(R_i):

            ksi = rng.standard_normal(n) # Generate standard normal random variables
            x = ksi / np.linalg.norm(ksi) 

            u = rng.uniform(0, 1) # Generate uniform random variable
            D_sq = scipy.stats.chi2.ppf((i-1 + u) / m, df = n) # Chi-squared distribution
            D = np.sqrt(D_sq) 

            Z = D * x # Stratified sample
            B = A @ Z # Simulated Brownian motion

            prices[(i-1)*R_i + j] = barrier_option_price(S0, K, C, r, sigma, T, n, B)

        stratum_vars[i-1] = np.var(prices[(i-1)*R_i : i*R_i], ddof=1)

        

    mean_price = np.mean(prices)
    est_var_theoretical = sum((1 / m) ** 2 * s2 / R_i for s2 in stratum_vars)
    print(est_var_theoretical)

    return mean_price, est_var_theoretical, prices

def stratified_sampling_optimal(S0, K, C, r, sigma, T, n = 1, m = 10, R=1000, seed = 17):
    """
    Estimates the price of a barrier option using stratified optimal sampling method.
    
    Parameters:
    S0 (float): Initial stock price.
    K (float): Strike price of the option.
    C (float): Barrier level of the option.
    r (float): Risk-free interest rate.
    sigma (float): Variance rate of the underlying asset (volatility squared).
    T (float): Time to maturity of the option.
    n (int): Number of time steps in the simulation.
    R (int): Number of simulations.
    m (int): Number of strata for stratified sampling.
    seed (int): Seed providing reproducability in RNG. 

    Returns:
    float: Estimated price of the barrier option.
    """

    rng = np.random.default_rng(seed)

    R_prime = 1000
    prices_pilot = np.zeros(R_prime)
    std_to_allocate = np.zeros(m)

    dt = T / n # Time increment
    timepoints = np.linspace(dt, T, n) # Time points
    sigma_matrix = np.zeros((n, n)) # Covariance matrix
    for i in range(n):
        for j in range(n):
            sigma_matrix[i, j] = min(timepoints[i], timepoints[j]) # Covariance structure
    
    A = scipy.linalg.cholesky(sigma_matrix, lower=True) # Cholesky decomposition

    # Pilot run 
    print(f"Running pilot stratified sampling with {R_prime} total samples and {m} strata...")

    for i in range(1, m+1):

        R_j_prime = R_prime // m
        pilot_samples = np.zeros(R_j_prime)

        for k in range(R_j_prime):
            U_j = rng.random()
            
            D_sq = scipy.stats.chi2.ppf((i-1 + U_j)/m, df=n)
            D = np.sqrt(D_sq)

            ksi = rng.standard_normal(n) # Generate standard normal random variables
            x = ksi / np.linalg.norm(ksi) 

            Z = D * x # Stratified sample
            B = A @ Z # Simulated Brownian motion

            pilot_samples[k] = barrier_option_price(S0, K, C, r, sigma, T, n, B)

        prices_pilot[(i-1)*R_j_prime : i*R_j_prime] = pilot_samples
        std_to_allocate[i-1] = np.std(pilot_samples, ddof=1) # Standard deviation for stratum i



    # Allocate samples based on standard deviation
    # If std is zero, allocating at least 2 samples to avoid division by zero 

    total_std = np.sum(std_to_allocate)
    R_allocated = np.full(m, 2, dtype=int) 

    to_allocate = R - 2 * m # Every stratum has at least 2 samples allocated, so we subtract 2*m from R to get the remaining samples to allocate


    if total_std == 0: 
        R_allocated += to_allocate // m 
        R_allocated[:to_allocate % m] += 1 

    else: 
        s = to_allocate * std_to_allocate / total_std
        res_opt_all = np.floor(s).astype(int)
        
        R_allocated += res_opt_all

        remaining_samples = to_allocate - np.sum(res_opt_all)
        indices = np.argsort(-(s-res_opt_all))
        R_allocated[indices[:remaining_samples]] += 1

    print(f"Allocated samples per stratum: {R_allocated}")
    print(f"Total allocated samples: {np.sum(R_allocated)}")


    # Optimal run with allocated samples

    print(f"Running optimal stratified sampling with {R} total samples and {m} strata...")
    prices_optimal = np.zeros(R)

    idx = 0
    means = np.zeros(m)
    variances = np.zeros(m)

    for i in range(1, m+1):

        R_i_opt = R_allocated[i-1]
        optimal_samples = np.zeros(R_i_opt)

        for k in tqdm.tqdm(range(R_i_opt)):
            U_j = rng.random() 
            D_sq = scipy.stats.chi2.ppf((i-1 + U_j)/m, df=n)
            D = np.sqrt(D_sq)

            ksi = rng.standard_normal(n) # Generate standard normal random variables
            x = ksi / np.linalg.norm(ksi) 

            Z = D * x # Stratified sample
            B = A @ Z # Simulated Brownian motion

            optimal_samples[k] = barrier_option_price(S0, K, C, r, sigma, T, n, B)

        prices_optimal[idx:idx + R_i_opt] = optimal_samples
        idx += R_i_opt

        means[i-1] = np.mean(optimal_samples)
        variances[i-1] = np.var(optimal_samples, ddof=1)

    mean_price = np.mean(means)
    est_var = (1/m)**2* np.sum((variances) / R_allocated)

    return mean_price, est_var, prices_optimal   

            

if __name__ == "__main__":

    # Parameters for testing the estimators
 
    S0 = 100
    K = 100
    r = 0.05
    sigma = 0.125
    T = 1 
    C = np.inf  # No barrier for the first test

    # mean_price_crude, est_variance_crude, prices_crude = crude_monte_carlo(S0, K, C=np.inf, r=r, sigma=sigma, T=T, n=1000, R=1000)

    # mean_price_crude_1, est_variance_crude_1, prices_crude_1 = crude_monte_carlo(S0, K, C=C, r=r, sigma=sigma, T=T, n=1, R=1000)
    # mean_price_antithetic, est_variance_antithetic, prices_antithetic = antithetic_variates(S0, K, C=C, r=r, sigma=sigma, T=T, R=1000, n=1)
    # mean_price_control, est_variance_control, prices_control = control_variates(S0, K, C=C, r=r, sigma=sigma, T=T, R=1000, n=1)
    mean_price_stratified_1, est_variance_stratified_1, prices_stratified_1 = stratified_sampling(S0, K, C=C, r=r, sigma=sigma, T=T, n=1, m=10, R=1000)
    mean_price_stratified, est_variance_stratified, prices_stratified = stratified_sampling(S0, K, C=C, r=r, sigma=sigma, T=T, n=1000, m=10, R=1000)
    mean_price_stratified_optimal, est_variance_stratified_optimal, prices_stratified_optimal = stratified_sampling_optimal(S0, K, C=C, r=r, sigma=sigma, T=T, n=1000, m=10, R=1000)


    # print(f"Crude Monte Carlo (n=1): Mean Price = {mean_price_crude_1}, Variance Error = {est_variance_crude_1}")
    # print(f"Crude Monte Carlo (n=1000): Mean Price = {mean_price_crude}, Variance Error = {est_variance_crude}")
    # print(f"Antithetic Variates: Mean Price = {mean_price_antithetic}, Variance Error = {est_variance_antithetic}")
    # print(f"Control Variates: Mean Price = {mean_price_control}, Variance Error = {est_variance_control}")
    # print(f"Stratified Sampling (n=1): Mean Price = {mean_price_stratified_1}, Variance Error = {est_variance_stratified_1}")
    # print(f"Stratified Sampling (n=1000): Mean Price = {mean_price_stratified}, Variance Error = {est_variance_stratified}")
    # print(f"Stratified Optimal Sampling (n=1): Mean Price = {mean_price_stratified_optimal}, Variance Error = {est_variance_stratified_optimal}")
    # print(f' Black Scholes Price = {black_scholes_price(S0, K, r, sigma, T)}')