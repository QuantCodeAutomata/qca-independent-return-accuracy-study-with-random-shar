import os
import numpy as np

# Conversion factor
ANN_TO_DAILY = 1.0 / np.sqrt(252)

# Quick-run mode: set QUICK_RUN=1 to use reduced replications for fast testing
_QUICK = os.environ.get('QUICK_RUN', '0') == '1'

# Common parameter grids
LAYOUTS_RANDOM = ['gaussian', 'uniform', 'bimodal']
LAYOUTS_FIXED = ['all_good', 'one_good', 'two_good']
N_REPS = 100 if _QUICK else 500        # Monte Carlo replications per parameter combo

# Exp 1 & 2 grids
K_GRID = [10, 100, 1000]
N_GRID = [504, 1008, 2016]             # days
SIGMA_ZETA_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]   # annualized
ZETA_0_GRID = [0.0, 0.5, 1.0, 1.5, 2.0]         # annualized fixed layouts

# Exp 3 (independent ranking)
N_CORNERS_IND = 100 if _QUICK else 500
N_GRID_RANKING = [126, 252, 504, 1008, 2016]
REPS_PER_SETTING = 4 if _QUICK else 8
K_BINS = [(10, 30), (31, 100), (101, 300), (301, 900), (901, 2500)]
SIGMA_BINS = [(0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0)]

# Exp 4 (correlated accuracy)
RHO_GRID = list(np.round(np.arange(0.05, 1.0, 0.10), 2))
SIGMA_ZETA_CORR = 0.5
K_CORR = 100
N_CORR = 1008

# Exp 5 (correlated ranking)
N_CORNERS_CORR = 200 if _QUICK else 800
RHO_BINS = [(0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 0.9)]
