# importing packages 

import matplotlib.pyplot as plt
import numpy as np
import scipy 
import tqdm
import pandas as pd
import os

# Loading data 

print(os.path.exists("../results/control_mc.csv"))

control_mc_data = pd.read_csv("../results/control_mc.csv")
antithetic_mc_data = pd.read_csv("../results/antithetic_mc.csv")
crude_mc_data = pd.read_csv("../results/crude_mc.csv")
stratified_mc_data = pd.read_csv("../results/stratified_mc.csv")
stratified_optimal_mc_data = pd.read_csv("../results/stratified_optimal_mc.csv")

# Comparison of estimators for n = 1, C = infinity 

x = np.array(1,1000,10)
fig, ax = plt.plot()
