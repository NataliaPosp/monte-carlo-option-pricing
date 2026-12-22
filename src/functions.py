## Module for simulating Brownian motion ##

## Importing needed packages ## 

import matplotlib.pyplot as plt
import numpy   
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
    timepoints = numpy.linspace(dt, T, n) # Time points
    sigma_matrix = np.zeros((n, n)) # Covariance matrix
    for i in range(n):
        for j in range(n):
            sigma_matrix[i, j] = min(timepoints[i], timepoints[j]) # Covariance structure

    A = scipy.linalg.cholesky(sigma_matrix, lower=True) # Cholesky decomposition
    B = A @ Z # Simulated Brownian motion

    return B 







