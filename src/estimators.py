## Module for estimators functions ##

## Importing needed packages ## 

import matplotlib.pyplot as plt
import numpy as np
import scipy 
import tqdm
import pandas as pd

from functions import brownian_motion, barrier_option_price

def crude_monte_carlo(S0, K, C, r, sigma, T, n, R, rng = np.random.default_rng(17)):
    """
    Estimates the price of a barrier option using crude Monte Carlo simulation.
    
    Parameters:
    S0 (float): Initial stock price.
    K (float): Strike price of the option.
    C (float): Barrier level of the option.
    r (float): Risk-free interest rate.
    sigma (float): Volatility of the underlying asset.
    T (float): Time to maturity of the option.
    n (int): Number of time steps in the simulation.
    R (int): Number of simulations.

    Returns:

    float: Estimated price of the barrier option.
    """

    prices = np.zeros(R)

    for i in tqdm.tqdm(range(R)):
        Z = rng.standard_normal(n)
        B = brownian_motion(Z, n)
        prices[i] = barrier_option_price(S0, K, C, r, sigma, T, n, B)

    mean_price = np.mean(prices)
    std_error = np.std(prices) / np.sqrt(R)

    return mean_price, std_error, prices

def antithetic_variates(S0, K, C, r, sigma, T, R = 1000, n = 1, rng = np.random.default_rng(17)):
    """
    Estimates the price of a barrier option using antithetic variates method.
    
    Parameters:
    S0 (float): Initial stock price.
    K (float): Strike price of the option.
    C (float): Barrier level of the option.
    r (float): Risk-free interest rate.
    sigma (float): Volatility of the underlying asset.
    T (float): Time to maturity of the option.
    n (int): Number of time steps in the simulation.
    R (int): Number of simulations.

    Returns:
    float: Estimated price of the barrier option.
    """

    prices = np.zeros(R)

    for i in tqdm.tqdm(range(R)):
        Z_1 = rng.standard_normal(n)
        Z_2 = -Z_1  # Antithetic variates
        B1 = brownian_motion(Z_1, n)
        B2 = brownian_motion(Z_2, n) 
        prices[i] = 0.5 * (barrier_option_price(S0, K, C, r, sigma, T, n, B1) +
                           barrier_option_price(S0, K, C, r, sigma, T, n, B2))

    mean_price = np.mean(prices)
    std_error = np.std(prices) / np.sqrt(R)

    return mean_price, std_error, prices

def control_variates(S0, K, C, r, sigma, T, R = 1000, n = 1, rng = np.random.default_rng(17)):
    """
    Estimates the price of a barrier option using control variates method.
    
    Parameters:
    S0 (float): Initial stock price.
    K (float): Strike price of the option.
    C (float): Barrier level of the option.
    r (float): Risk-free interest rate.
    sigma (float): Volatility of the underlying asset.
    T (float): Time to maturity of the option.
    n (int): Number of time steps in the simulation.
    R (int): Number of simulations.

    Returns:
    float: Estimated price of the barrier option.
    """

    prices = np.zeros(R) 
    control_prices = np.zeros(R)

    for i in tqdm.tqdm(range(R)):
        Z = rng.standard_normal(n)
        B = brownian_motion(Z, n)
        prices[i] = barrier_option_price(S0, K, C, r, sigma, T, n, B)
        control_prices[i] = B[-1] # Control variate

    # Calculate the covariance and variance

    cov = np.cov(prices, control_prices)[0,1]
    var = np.var(control_prices)
    c_optimal = cov / var

    # Adjust the prices using the control variate
    adjusted_prices = prices - c_optimal * (control_prices - np.mean(control_prices))

    mean_price = np.mean(adjusted_prices)
    std_error = np.std(adjusted_prices) / np.sqrt(R)

    return mean_price, std_error

def stratified_sampling(S0, K, C, r, sigma, T, n = 1, m = 10, R=1000, rng = np.random.default_rng(17)):
    """
    Estimates the price of a barrier option using stratified sampling method.
    
    Parameters:
    S0 (float): Initial stock price.
    K (float): Strike price of the option.
    C (float): Barrier level of the option.
    r (float): Risk-free interest rate.
    sigma (float): Volatility of the underlying asset.
    T (float): Time to maturity of the option.
    n (int): Number of time steps in the simulation.
    R (int): Number of simulations.
    m (int): Number of strata for stratified sampling.

    Returns:
    float: Estimated price of the barrier option.
    """

    prices = np.zeros(R)

    dt = T / n # Time increment
    timepoints = np.linspace(dt, T, n) # Time points
    sigma_matrix = np.zeros((n, n)) # Covariance matrix
    for i in range(n):
        for j in range(n):
            sigma_matrix[i, j] = min(timepoints[i], timepoints[j]) # Covariance structure
    
    A = scipy.linalg.cholesky(sigma_matrix, lower=True) # Cholesky decomposition

    R_i = R // m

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

    mean_price = np.mean(prices)
    std_error = np.std(prices) / np.sqrt(R)

    return mean_price, std_error, prices

    

if __name__ == "__main__":

    # Parameters for testing the estimators
 
    S0 = 100
    K = 100
    r = 0.05
    sigma = 0.125
    T = 1 

    mean_price_crude, std_error_crude, prices_crude = crude_monte_carlo(S0, K, C=110, r=r, sigma=sigma, T=T, n=1000, R=1000)

    mean_price_crude_1, std_error_crude_1, prices_crude_1 = crude_monte_carlo(S0, K, C=110, r=r, sigma=sigma, T=T, n=1, R=1000)
    # mean_price_antithetic, std_error_antithetic, prices_antithetic = antithetic_variates(S0, K, C=110, r=r, sigma=sigma, T=T, R=1000, n=1)
    # mean_price_control, std_error_control = control_variates(S0, K, C=110, r=r, sigma=sigma, T=T, R=1000, n=1)
    mean_price_stratified_1, std_error_stratified_1, prices_stratified_1 = stratified_sampling(S0, K, C=110, r=r, sigma=sigma, T=T, n=1, m=10, R=1000)
    mean_price_stratified, std_error_stratified, prices_stratified = stratified_sampling(S0, K, C=110, r=r, sigma=sigma, T=T, n=1000, m=10, R=1000)

    print(f"Crude Monte Carlo (n=1): Mean Price = {mean_price_crude_1}, Std Error = {std_error_crude_1}")
    print(f"Crude Monte Carlo (n=1000): Mean Price = {mean_price_crude}, Std Error = {std_error_crude}")
    # print(f"Antithetic Variates: Mean Price = {mean_price_antithetic}, Std Error = {std_error_antithetic}")
    # print(f"Control Variates: Mean Price = {mean_price_control}, Std Error = {std_error_control}")
    print(f"Stratified Sampling (n=1): Mean Price = {mean_price_stratified_1}, Std Error = {std_error_stratified_1}")
    print(f"Stratified Sampling (n=1000): Mean Price = {mean_price_stratified}, Std Error = {std_error_stratified}")




