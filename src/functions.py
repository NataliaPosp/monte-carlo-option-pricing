## Module for simulating Brownian motion ##

## Importing needed packages ## 

import matplotlib.pyplot as plt
import numpy as np
import scipy 
import tqdm
import pandas as pd


def brownian_motion(Z, n, T = 1):
    """
    Simulates Brownian motion using the given parameters.

    Parameters:
    Z (numpy.ndarray): Array of standard normal random variables.
    n (int): Number of steps in the simulation.
    T (float): Total time of the simulation.


    Returns:
    numpy.ndarray: Array representing the simulated Brownian motion.
    """

    dt = T / n # Time increment
    timepoints = np.linspace(dt, T, n) # Time points
    sigma_matrix = np.zeros((n, n)) # Covariance matrix
    for i in range(n):
        for j in range(n):
            sigma_matrix[i, j] = min(timepoints[i], timepoints[j]) # Covariance structure

    A = scipy.linalg.cholesky(sigma_matrix, lower=True) # Cholesky decomposition
    B = A @ Z # Simulated Brownian motion

    return B 

def plot_brownian_motion(B, T = 1): # AI generated code 
    """
    Plots the simulated Brownian motion.

    Parameters:
    B (numpy.ndarray): Array representing the simulated Brownian motion.
    T (float): Total time of the simulation.
    """

    n = len(B) # Number of steps
    dt = T / n # Time increment
    timepoints = np.linspace(dt, T, n) # Time points

    plt.figure(figsize=(10, 6))
    plt.plot(timepoints, B, label='Brownian Motion', color='blue')
    plt.title('Simulated Brownian Motion')
    plt.xlabel('Time')
    plt.ylabel('Value')
    plt.grid()
    plt.legend()
    plt.show()

# Z = np.random.normal(0, 1, 1000) # Generate standard normal random variables
# B = brownian_motion(Z, 1000) # Simulate Brownian motion
# plot_brownian_motion(B) # Plot the simulated Brownian motion








