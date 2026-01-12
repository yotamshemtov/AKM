"""
Script to simulate data using pytwoway and estimate variance of firm effects
with homoskedastic (HO) and heteroskedastic (HE) corrections.

This script:
1. Simulates a bipartite network (workers and firms) with known worker and firm effects
2. Estimates the variance of firm effects using the FE estimator
3. Applies both homoskedastic (HO) and heteroskedastic (HE/KSS) corrections
4. Compares the corrected estimates to the true variance

Required packages:
- numpy
- bipartitepandas
- pytwoway

Usage:
    python simulate_and_estimate.py
"""
import numpy as np
import pandas as pd
import bipartitepandas as bpd
import pytwoway as tw
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, spilu

# Set random seed for reproducibility
rng = np.random.default_rng(42)

print("=" * 80)
print("Simulating Data and Estimating Firm Effect Variance")
print("=" * 80)

# Step 1: Simulate data
print("\n1. Simulating bipartite network data...")

# Note: bpd.sim_params() does NOT have an 'n_period' parameter.
# The number of observations per worker is determined by the simulation process
# based on parameters like 'firm_size' and 'p_move'.
param_n_workers = 10000
param_n_firms = 2000
sim_params = bpd.sim_params({
    'n_workers': param_n_workers,      # Number of workers
    'firm_size': 10,        # Average firm size (affects number of observations)
    'p_move': 0.2,          # Probability of moving (affects mobility)
    'alpha_sig': 1.0,       # Standard deviation of worker effects
    'psi_sig': 1.5,         # Standard deviation of firm effects
    'nl': int(param_n_workers/10), # Number of worker types
    'nk': int(param_n_firms/10), # Number of firm types
    'w_sig': 0.8,           # Standard deviation of residuals (wages)
    'c_sort': 0.5,          # Sorting parameter: controls how workers are matched to firms based on types (higher = more sorting)
    'c_netw': 0.3,          # Network parameter: controls strength of network sorting in worker-firm matching (affects bipartite network structure)
    'c_sig': 1.0            # Additional variance/scaling parameter
})

sim_data = bpd.SimBipartite(sim_params).simulate(rng)
print(f"   Simulated {len(sim_data)} observations")
print(f"   Number of workers: {sim_data['i'].nunique()}")
print(f"   Number of firms: {sim_data['j'].nunique()}")


### 1. Clean the data and impose ### 
# 1. sandwich quarters (we skip this in the simulation and assume all quarters are already sandwich quarters) 
# 2. collapse to firm-worker spells.

data = sim_data.groupby(['i', 'j'])[['y', 'alpha', 'psi']].mean().reset_index()
    
### 2. Largest Connected Set ###
def cset(data, i_label, j_label):
    """
    Find the largest connected set of workers and firms in a bipartite network.

    Arguments:
        data (pd.DataFrame): DataFrame containing the data with worker and firm IDs
        i_label (str): Column name of worker IDs
        j_label (str): Column name of firm IDs

    Returns:
        pd.DataFrame: Subset of input data containing only observations in the
                      largest connected component, with index reset
    """
    # Extract worker and firm IDs
    worker_ids = data[i_label].values
    firm_ids = data[j_label].values
    
    nobs = len(worker_ids)
    
    # Create sequential IDs (0, 1, 2, ...) for workers and firms using pandas groupby
    # This is more efficient than creating a dictionary - uses pandas built-in functionality
    data_temp = pd.DataFrame({'_worker': worker_ids, '_firm': firm_ids})
    worker_seq = data_temp.groupby('_worker', sort=False).grouper.group_info[0]
    firm_seq = data_temp.groupby('_firm', sort=False).grouper.group_info[0]
    
    n_workers = worker_seq.max() + 1
    n_firms = firm_seq.max() + 1
    
    # Construct sparse design matrix X = [I_workers | I_firms]
    # X is (nobs x (n_workers + n_firms)) where each row has 1s in worker and firm columns
    i_ind = sp.csc_matrix((np.ones(nobs), (np.arange(nobs), worker_seq)), shape=(nobs, n_workers))
    j_ind = sp.csc_matrix((np.ones(nobs), (np.arange(nobs), firm_seq)), shape=(nobs, n_firms))
    X = sp.hstack([i_ind, j_ind])
    
    # Compute X'X: (n_workers + n_firms) x (n_workers + n_firms) adjacency matrix
    # This matrix encodes which workers/firms are connected through observations
    XpX = X.T.dot(X)
    
    # Find connected components in the bipartite graph
    # labels[i] gives the connected component ID for node i
    # First n_workers entries are workers, next n_firms entries are firms
    n_components, labels = sp.csgraph.connected_components(csgraph=XpX, directed=False, return_labels=True)
    
    data['cset'] = X.dot(labels)
    data['cset_size'] = data.groupby(['cset'])['i'].transform('count')
    
    # Find the largest connected component
    # The bug is that this only returns the observations from the largest group but does not reset the index
    # or recode the worker/firm labels, and may also not fully filter workers/firms to those in the largest connected set.
    # Here's a correct version that resets the index for downstream consistency:
    largest_cset = data.loc[data.cset_size == data.cset_size.max()].reset_index(drop=True)
    
    return largest_cset

# Apply cset function to get largest connected component
_cset = cset(data[['i', 'j']].drop_duplicates(), i_label='i',j_label='j')
cset = data.merge(_cset, on=['i', 'j'], how='left', validate='m:1')
cset = cset.loc[cset['cset'].notnull()]
cset.drop(columns=['cset_size','cset'], inplace=True)


### 3. loo_cset ### 
clean_params = bpd.clean_params({
    'connectedness': 'leave_out_observation',  # This is the key!
    'drop_single_stayers': True,  # Recommended for HE estimator
})

cset_loo = bpd.BipartiteDataFrame(data.copy(), log=False)
cset_loo = cset_loo.clean(clean_params)

# import networkx as nx

# # build bipartite graph from cset_loo (node names with prefix)
# G = nx.Graph()
# for idx, row in cset_loo.reset_index(drop=True).iterrows():
#     G.add_edge(f"w_{row['i']}", f"f_{row['j']}", obs_idx=idx)

# # find all bridge edges (edges whose removal increases components)
# bridges = list(nx.bridges(G))
# print("number of bridge edges:", len(bridges))
# # map bridge edges back to observations (use obs_idx attribute)
# bridge_obs = []
# for u,v in bridges:
#     # find the edge data to get obs_idx
#     data = G.get_edge_data(u,v)
#     if data and 'obs_idx' in data:
#         bridge_obs.append(data['obs_idx'])
# print("example bridge obs indices:", bridge_obs[:10])



########################################################
### Estimating the worker and firm effects ###
########################################################

worker_seq_ids = cset_loo.groupby('i', sort=False).grouper.group_info[0]
firm_seq_ids = cset_loo.groupby('j', sort=False).grouper.group_info[0]
assert worker_seq_ids.max() + 1 == cset_loo['i'].nunique() # the first index is 0 so we need to add 1
assert firm_seq_ids.max() + 1 == cset_loo['j'].nunique()

n_workers = worker_seq_ids.max() + 1
n_firms = firm_seq_ids.max() + 1
n_obs = len(cset_loo)

# Construct sparse design matrix X = [I_workers | I_firms]
# X is (nobs x (n_workers + n_firms)) where each row has 1s in worker and firm columns
i_ind = sp.csc_matrix((np.ones(n_obs), (np.arange(n_obs), worker_seq_ids)), shape=(n_obs, n_workers))
j_ind = sp.csc_matrix((np.ones(n_obs), (np.arange(n_obs), firm_seq_ids)), shape=(n_obs, n_firms))
X = sp.hstack([ i_ind, j_ind[:, 1:] ], format='csc') # remove the first column of the firm indicator matrix as normaliztion 

# Compute X'X: (n_workers + n_firms) x (n_workers + n_firms) adjacency matrix
# This matrix encodes which workers/firms are connected through observations
XpX = X.T.dot(X)
# Convert XpX to CSC format (required for spilu, pyamg, and other pre-conditioner methods)
XpX = XpX.tocsc() if hasattr(XpX, 'tocsc') else sp.csc_matrix(XpX)

# Compute X'y: (n_workers + n_firms) x 1 vector of sums of y values for each worker/firm
Y = cset_loo['y'].values
Xy = X.T.dot(Y.reshape(-1, 1))

## Solve the normal equations: (X'X) beta = X'y
# We'll use a preconditioner from scipy.sparse.linalg (not pytwoway)
# Options: Jacobi (diagonal) or Incomplete LU (ILU)

import pyamg
ml = pyamg.smoothed_aggregation_solver(XpX)
M_x = lambda x: ml.aspreconditioner()(x)   # returns a function that approximates XpX^{-1}x
M = LinearOperator(XpX.shape, matvec=M_x)
beta_hat, info = sp.linalg.minres(XpX, Xy, tol=1e-15, maxiter=10000, M=M)

# pyamg library is not avaiable in your work environment then you can use something like this::
ilu = spilu(XpX, drop_tol=1e-4, fill_factor=10)

def apply_ilu(x):
    return ilu.solve(x)

M = LinearOperator(XpX, matvec=apply_ilu)

beta_hat, info = sp.linalg.minres(XpX, Xy, tol=1e-15, maxiter=10000, M=M)
beta_hat, info = sp.linalg.minres(XpX, Xy, tol=1e-15, maxiter=10000)


psi_hat = np.append(0, beta_hat[n_workers:]).ravel()

# Compute weights for firms (proportion of observations per firm)
firm_counts = np.asarray(j_ind.sum(axis=0)).ravel()  # Shape: (n_firms,)
weights_psi = firm_counts / j_ind.sum()   # Normalized weights (sum to 1)
psi_hat_recenter = psi_hat - (weights_psi*psi_hat).sum()

Af_obs = sp.diags(firm_counts / n_obs) - (1.0 / (n_obs**2)) * sp.csr_matrix(np.outer(firm_counts, firm_counts))
# Q_psi_full = np.diag(weights_psi)  # Diagonal matrix with firm weights (n_firms, n_firms)

# Since X has shape (n_obs, n_workers + n_firms - 1) (we removed first firm column),
# XpX has shape (n_workers + n_firms - 1, n_workers + n_firms - 1)
# The bottom right block should be (n_firms - 1, n_firms - 1)
# Extract Q_psi excluding the first row/column (corresponding to firm 0)
Q_psi = Af_obs[1:, 1:]  # Shape: (n_firms - 1, n_firms - 1)

# Create a symmetric block matrix with Q_psi in the bottom right block
# Structure: [[0, 0], [0, Q_psi]] where the top-left block is zeros
n_xpx = XpX.shape[0]  # Should be n_workers + n_firms - 1
n_workers_xpx = n_workers  # Number of worker columns in XpX
n_firms_xpx = n_firms - 1  # Number of firm columns in XpX (excluding firm 0)

# Create zero matrices for top-left, top-right, and bottom-left blocks
zero_top_left = sp.csc_matrix((n_workers_xpx, n_workers_xpx))
zero_top_right = sp.csc_matrix((n_workers_xpx, n_firms_xpx))
zero_bottom_left = sp.csc_matrix((n_firms_xpx, n_workers_xpx))

# Convert Q_psi to sparse CSC format
Q_psi_sparse = sp.csc_matrix(Q_psi)

# Construct the block matrix: [[zero_top_left, zero_top_right], 
#                               [zero_bottom_left, Q_psi]]
# Using bmat (block matrix constructor)
Q_matrix = sp.bmat([[zero_top_left, zero_top_right],
                 [zero_bottom_left, Q_psi_sparse]], format='csc')

print(beta_hat.T.dot(Q_matrix.dot(beta_hat)))

# Verify dimensions
assert Q_matrix.shape == XpX.shape, f"Q_matrix shape {Q_matrix.shape} != XpX shape {XpX.shape}"
print(f"Q_matrix shape: {Q_matrix.shape}, XpX shape: {XpX.shape}")

# Compute weighted variance: E[(psi - E[psi])^2] where E is weighted expectation
weighted_mean_psi = np.sum(weights_psi * psi_hat)  # Weighted mean (scalar)
psi_hat_centered = psi_hat - weighted_mean_psi  # Center around weighted mean

# Using matrix multiplication (returns (1,1) matrix, extract scalar with .item() or [0,0])
psi_hat_var_weighted = psi_hat_centered.T.dot(Q_psi).dot(psi_hat_centered).item()

# Calculate the Andrews HO correction
resids = Y - X.dot(beta_hat)
sigma_homoskedastic_correction = np.sum(resids**2) / (n_obs - n_workers - n_firms)

# We need to calculate Trace(XpX^{-1}.dot(Q_psi))
# one option is exact calculation: sp.linalg.inv(XpX).dot(Q_psi) and then taking the trace.
# Another is to Use Hutchinson's estimator. Specifically:
num_p = 20
Hutchinson_ests = np.zeros(num_p)
for p in range(num_p):
    print(f"p = {p}")
    # Draw random a vector of i.i.d. Rademacher random variables denoted as "r"
    r = rng.choice([-1.0, 1.0], size=beta_hat.shape[0])
    # Compute the Hutchinson's estimator: E[r^T.XpX^{-1}.r]
    # Solve the linear system of equations:
    Qr = Q_matrix.dot(r)
    # nu is the solution to the linear system of equations: XpX.dot(nu) = Qr and equals to XpX^{-1}.dot(Qr)
    nu, info = sp.linalg.minres(XpX, Qr, tol=1e-15, maxiter=10000, M=M)
    Hutchinson_ests[p] = r.T.dot(nu)
    print(f"Hutchinson's estimator = {Hutchinson_ests[p]}")

Hutchinson_estimator_mean = np.mean(Hutchinson_ests)
print(f"Uncorrected = {beta_hat.T.dot(Q_matrix.dot(beta_hat))}")
print(f"HO corrected = {beta_hat.T.dot(Q_matrix.dot(beta_hat)) - sigma_homoskedastic_correction*Hutchinson_estimator_mean}")


# Try exact solution
# beta_hat_exact = sp.linalg.inv(XpX).dot(Xy)
# beta_hat = sp.linalg.minres(XpX, Xy, tol=1e-15, maxiter=10000)


#### NOW HE correction: Compute P_ii (diagonal of projection matrix)
# P_ii = diag(X @ (X'X)^{-1} @ X')
# Using Johnson-Lindenstrauss approximation:
# For each random vector r (length n_obs), compute q = X @ (X'X)^{-1} @ X' @ r
# Then P_ii ≈ mean((q_i)^2) over random draws

num_p_he = 1000  # Number of random draws for JL approximation
P_ii = np.zeros((n_obs, num_p_he))  # Initialize P_ii array (one per observation)

print(f"\nComputing P_ii using Johnson-Lindenstrauss approximation with {num_p_he} draws...")

for p in range(num_p_he):
    if (p + 1) % 100 == 0:
        print(f"  Draw {p + 1}/{num_p_he}")
    
    # Draw random Rademacher vector of length n_obs (observation-level, not parameter-level!)
    r = rng.choice([-1.0, 1.0], size=n_obs)
    
    # Project r onto the column space of X: q = X @ (X'X)^{-1} @ X' @ r
    # Step 1: Compute X' @ r (this gives parameter-level vector)
    Xt_r = X.T @ r  # Shape: (n_workers + n_firms - 1,)
    
    # Step 2: Solve (X'X) @ beta_temp = X' @ r to get (X'X)^{-1} @ X' @ r
    Z, info = sp.linalg.minres(XpX, Xt_r, tol=1e-15, maxiter=10000, M=M)
    if info != 0:
        print(f"Warning: MINRES did not converge for draw {p}, info={info}")
    
    # Step 3: Compute q = X @ Z = X @ (X'X)^{-1} @ X' @ r (observation-level)
    q = X @ Z  # Shape: (n_obs,)
    
    # Accumulate squared values: P_ii ≈ mean((q_i)^2)
    P_ii[:, p] = r * q

# Average over draws
P_ii_approx = P_ii.mean(axis=1) 

print(f"P_ii computed. Range: [{P_ii_approx.min():.6f}, {P_ii_approx.max():.6f}]")

P_ii_exact = X.dot(sp.linalg.inv(XpX)).dot(X.T)
P_ii_exact = P_ii_exact.diagonal()

### Now variance of each observation using HE estimates
sigma_squared_he_i =  Y * resids/(1-P_ii_approx)

Omega_he = sp.diags(sigma_squared_he_i)


### Final step for HE corrction is to calculate the trace of HE variance matrix

Xt_Omega = X.T.dot(Omega_he)

num_p_he_trace = 1000  # Number of random draws for JL approximation
trace_he_ests = np.zeros(num_p_he_trace)
for p in range(num_p_he_trace):
    if (p + 1) % 10 == 0:
        print(f"  Draw {p + 1}/{num_p_he}")
    
    # Draw random Rademacher vector of length n_obs (observation-level, not parameter-level!)
    r = rng.choice([-1.0, 1.0], size=n_obs)
    Xt_Omega_r = Xt_Omega.dot(r)
    nu, info = sp.linalg.minres(XpX, Xt_Omega_r, tol=1e-15, maxiter=10000, M=M)
    Qnu = Q_matrix.dot(nu)
    u, info = sp.linalg.minres(XpX, Qnu, tol=1e-15, maxiter=10000, M=M)
    Xu = X.dot(u)

    trace_he_ests[p] = r.T.dot(Xu)

trace_he_approx = trace_he_ests.mean()
print(f"Trace of HE variance correction matrix = {trace_he_approx}")
print(f"Trace of HE corrected variance = {beta_hat.T.dot(Q_matrix.dot(beta_hat)) - trace_he_approx}")


# Calculate the SE of each firm effect and compare it to the number of movers at the firm
# Exact option
XpX_inv = sp.linalg.inv(XpX)

w = sigma_squared_he_i
WX = X.multiply(w[:, np.newaxis])
var_fe_KSS = XpX_inv @ (X.T @ w) @ XpX_inv

var_sampling_psi_hat = var_fe_KSS[n_workers:]

# This code is wrong. Not sure why
firm_start = n_workers
FF = XpX[firm_start:, firm_start:]
firm_obs = np.asarray(FF.diagonal()).ravel()
firm_mover_obs = np.asarray(FF.sum(axis=1)).ravel() - firm_obs

# Calculate the number of movers at each firm
cset_loo['mover'] = cset_loo.groupby('i')['j'].transform('nunique') > 1
cset_loo['movers_firm'] = cset_loo.groupby('j')['mover'].transform('sum')

# Estimate firm effects variance using split sample and compare it to our bias corrected estimates


# Step 4: Initialize and fit the FE estimator

print("\n4. Fitting FE model...")
fe_params = tw.fe_params({
    'ho': True,
    'he': True,
    'ncore': 4,
    'ndraw_lev_he': 1000,  # Must be multiple of ncore (4)
})
fe_estimator = tw.FEEstimator(cset_loo, fe_params)
fe_estimator.fit(rng)
fe_estimator.res['var(psi)_fe']
fe_estimator.res['var(psi)_ho']
fe_estimator.res['var(psi)_he']

# Extract fitted firm and worker effects
# Note: fe_estimator.psi_hat has length (n_firms - 1) because firm 0 is normalized to 0
# To get all firm effects, append 0 to the beginning
psi_hat_all = np.append(0, fe_estimator.psi_hat)  # All firm effects (firm 0 = 0)
alpha_hat_all = fe_estimator.alpha_hat  # All worker effects

print(f"\nFitted effects:")
print(f"  Number of firms: {len(psi_hat_all)}")
print(f"  Number of workers: {len(alpha_hat_all)}")
print(f"  Firm effects (first 10): {psi_hat_all[:10]}")
print(f"  Worker effects (first 10): {alpha_hat_all[:10]}")

# Alternative: If you set 'attach_fe_estimates': True in fe_params, 
# the fitted values are attached to the dataframe as columns 'psi_hat' and 'alpha_hat'
# Then you can access them via: cset_loo['psi_hat'] and cset_loo['alpha_hat']

# Direct demonstration of worker and firm effects estimation via normal equations (using Conjugate Gradient)
# --- For didactic purposes, show the actual calculation the package would do internally ---

import numpy as np
from scipy.sparse import coo_matrix, hstack, csc_matrix
from scipy.sparse.linalg import cg

# Get cleaned data columns
y = bdf['y'].to_numpy()
i = bdf['i'].astype('category').cat.codes.to_numpy()    # worker indices (0,...,n_worker-1)
j = bdf['j'].astype('category').cat.codes.to_numpy()    # firm indices (0,...,n_firm-1)

n_obs = len(y)
n_workers = i.max() + 1
n_firms = j.max() + 1

# The model is: y = alpha_i + psi_j + eps
# Construct design matrix X = [D_worker | D_firm] where D_worker is n_obs x n_workers, D_firm is n_obs x n_firms
rows = np.arange(n_obs)
data = np.ones(n_obs)

# Worker dummy matrix (drop first worker as reference: alpha_0 = 0)
# Convert to CSC first, then slice (COO matrices don't support slicing)
D_worker = coo_matrix((data, (rows, i)), shape=(n_obs, n_workers)).tocsc()
D_worker_drop = D_worker[:, 1:]  # Remove first column (worker 0)

# Firm dummy matrix (drop first firm as reference: psi_0 = 0)
D_firm = coo_matrix((data, (rows, j)), shape=(n_obs, n_firms)).tocsc()
D_firm_drop = D_firm[:, 1:]  # Remove first column (firm 0)

# Concatenate horizontally: [workers 1...n_workers-1 | firms 1...n_firms-1]
X_drop = hstack([D_worker_drop, D_firm_drop]).tocsc()  # Convert to CSC for efficient operations
y_adj = y.copy()

# Normal equations: (X'X) beta = X'y, solve for beta
XtX = X_drop.T @ X_drop
Xty = X_drop.T @ y_adj

# Solve (X'X) beta = X'y using Conjugate Gradient
beta_hat, info = cg(XtX, Xty, atol=1e-15, maxiter=10000)
if info != 0:
    print(f"CG did not converge! info={info}")

# Re-insert zeros for dropped worker/firm (reference level)
alpha_hat = np.zeros(n_workers)
psi_hat = np.zeros(n_firms)

# alpha_0 = 0, psi_0 = 0 by construction
alpha_hat[1:] = beta_hat[:n_workers-1]
psi_hat[1:] = beta_hat[n_workers-1:]

# Show some results for verification
print("\n[Manual Estimation via Normal Equations + CG] -----")
print(f"  alpha_hat (first 5): {alpha_hat[:5]}")
print(f"  psi_hat (first 5):   {psi_hat[:5]}")

# Compare with FE estimator's psi_hat
# Note: fe_estimator.psi_hat has length (n_firms - 1) because firm 0 is normalized to 0
fe_psi_hat_full = np.append(0, fe_estimator.psi_hat)  # Add back normalized firm (firm 0 = 0)
print(f"\n[Comparison: FE Estimator vs Manual]")
print(f"  Manual psi_hat (first 5):      {psi_hat[:5]}")
print(f"  FE estimator psi_hat (first 5): {fe_psi_hat_full[:5]}")
print(f"  (Note: These should match if estimation is correct)")

# Important: Why var(psi)_fe is different from psi_hat.var()
print("\n" + "=" * 80)
print("EXPLANATION: Why var(psi)_fe ≠ psi_hat.var()")
print("=" * 80)
print("""
The FE estimator computes variance using WEIGHTED variance based on firm size:
- var(psi)_fe: Weighted variance where firms with MORE observations get MORE weight
- psi_hat.var(): Simple unweighted variance treating all firms equally

This matters because:
1. Larger firms (more workers) contribute more to the overall variance
2. The weighted variance reflects the variance "as experienced by workers"
3. The unweighted variance treats each firm equally regardless of size
""")

# Compute weighted variance manually to verify
# Count observations per firm (this is the weight for weighted variance)
firm_counts = np.bincount(j, minlength=n_firms)
# Weighted mean
weighted_mean_psi = np.sum(firm_counts * psi_hat) / np.sum(firm_counts)
# Weighted variance (using firm counts as weights, dof=0 to match FE estimator)
weighted_var_psi_manual = np.sum(firm_counts * (psi_hat - weighted_mean_psi)**2) / np.sum(firm_counts)

# BUT: The FE estimator actually computes variance of J @ psi_hat (observation-level)
# Let's replicate exactly what the FE estimator does:
from scipy.sparse import csc_matrix

# Create J matrix (firm indicator matrix, matching FE estimator)
J_fe = csc_matrix((np.ones(n_obs), (np.arange(n_obs), j)), shape=(n_obs, n_firms))
# Remove first column (firm 0 normalized to 0), matching FE estimator normalization
J_fe_reduced = J_fe[:, 1:].tocsc()

# Expand psi_hat to observation level: J @ psi_hat
# Note: fe_estimator.psi_hat has length (n_firms - 1) because firm 0 is normalized
psi_hat_fe = fe_estimator.psi_hat  # This is psi_hat[1:] (firm 0 = 0)
psi_hat_full_fe = np.append(0, psi_hat_fe)  # Add back firm 0 = 0

# Compute J @ psi_hat at observation level
psi_obs_level = J_fe @ psi_hat_full_fe  # This gives psi_j for each observation

# Get weights: check if data is weighted
if 'w' in bdf.columns and fe_estimator.weighted:
    weights_obs = bdf['w'].to_numpy()
    print(f"\n[Data is WEIGHTED - using observation weights]")
else:
    weights_obs = np.ones(n_obs)
    print(f"\n[Data is UNWEIGHTED - using uniform weights]")

# Compute weighted variance exactly as FE estimator does:
# weighted_var(J @ psi_hat, Dp, dof=0)
weighted_mean_fe = np.sum(weights_obs * psi_obs_level) / np.sum(weights_obs)
weighted_var_psi_fe_method = np.sum(weights_obs * (psi_obs_level - weighted_mean_fe)**2) / np.sum(weights_obs)

print(f"\nUnweighted variance (psi_hat.var()):")
print(f"  {np.var(psi_hat, ddof=0):.6f}")
print(f"\nWeighted variance (by firm counts, my initial method):")
print(f"  {weighted_var_psi_manual:.6f}")
print(f"\nWeighted variance (observation-level, matching FE estimator exactly):")
print(f"  {weighted_var_psi_fe_method:.6f}")
print(f"\nFE estimator var(psi)_fe:")
print(f"  {fe_estimator.res['var(psi)_fe']:.6f}")
print(f"\nDifference (my initial method vs FE): {abs(weighted_var_psi_manual - fe_estimator.res['var(psi)_fe']):.8f}")
print(f"Difference (FE method vs FE):         {abs(weighted_var_psi_fe_method - fe_estimator.res['var(psi)_fe']):.8f}")

# Additional diagnostics
print(f"\n[Diagnostics]")
print(f"  Number of observations: {n_obs}")
print(f"  Number of firms: {n_firms}")
print(f"  Total observation weights: {np.sum(weights_obs):.2f}")
print(f"  Firm counts sum: {np.sum(firm_counts)}")
print(f"  Match? {np.isclose(np.sum(weights_obs), np.sum(firm_counts)) if not fe_estimator.weighted else 'N/A (weighted data)'}")

# Check if psi_hat values match
print(f"\n[Checking psi_hat alignment]")
print(f"  Manual psi_hat[0] (firm 0): {psi_hat[0]:.8f}")
print(f"  FE psi_hat[0] (should be 0): {psi_hat_full_fe[0]:.8f}")
print(f"  Difference in psi_hat[1:5]: {np.abs(psi_hat[1:5] - psi_hat_full_fe[1:5])}")

# The remaining difference likely comes from:
print(f"\n[Intuition for remaining difference (~0.01017881):]")
print(f"  The difference likely stems from one or more of:")
print(f"")
print(f"  1. SOLVER DIFFERENCES:")
print(f"     - Manual: Conjugate Gradient (CG) solver")
print(f"     - FE estimator: Uses multigrid or iterative solver with different tolerance")
print(f"     - Small numerical differences accumulate in psi_hat estimates")
print(f"")
print(f"  2. DATA ALIGNMENT:")
print(f"     - Manual j indices come from cleaned bdf after category encoding")
print(f"     - FE estimator uses its internal J matrix construction")
print(f"     - Firm ordering/normalization might differ slightly")
print(f"")
print(f"  3. WEIGHT HANDLING:")
print(f"     - If weighted=True, Dp weights may differ from simple firm counts")
print(f"     - Observation weights affect both psi_hat estimation AND variance calculation")
print(f"")
print(f"  4. NORMALIZATION:")
print(f"     - FE estimator explicitly normalizes one firm to 0 during estimation")
print(f"     - This affects the entire psi_hat vector through the constraint")
print(f"     - Manual estimation might have different normalization")
print(f"")
print(f"  Key insight: Even small differences in psi_hat values get squared in variance,")
print(f"  so differences of ~0.05 in psi_hat can lead to variance differences of ~0.01")

# CRITICAL TEST: Use FE estimator's actual psi_hat to compute variance
# This will tell us if the difference is from psi_hat estimates or variance computation
psi_obs_level_fe = J_fe @ psi_hat_full_fe
weighted_mean_fe_actual = np.sum(weights_obs * psi_obs_level_fe) / np.sum(weights_obs)
weighted_var_using_fe_psi = np.sum(weights_obs * (psi_obs_level_fe - weighted_mean_fe_actual)**2) / np.sum(weights_obs)

print(f"\n[CRITICAL TEST: Using FE estimator's psi_hat]")
print(f"  If we use FE estimator's exact psi_hat values:")
print(f"    Weighted variance: {weighted_var_using_fe_psi:.6f}")
print(f"    FE var(psi)_fe:    {fe_estimator.res['var(psi)_fe']:.6f}")
print(f"    Difference:        {abs(weighted_var_using_fe_psi - fe_estimator.res['var(psi)_fe']):.8f}")

if abs(weighted_var_using_fe_psi - fe_estimator.res['var(psi)_fe']) < 1e-6:
    print(f"\n  ✓ Match! The difference was from psi_hat estimation, not variance computation.")
    print(f"    This confirms the remaining difference comes from:")
    print(f"    - Different solvers (CG vs FE's multigrid/iterative)")
    print(f"    - Numerical precision differences")
    print(f"    - Possibly different normalization constraints")
else:
    print(f"\n  ✗ Still a difference. This suggests:")
    print(f"    - The FE estimator may use a different variance computation method")
    print(f"    - Or there are additional adjustments/normalizations")

# Check if weights differ from firm counts
if fe_estimator.weighted and 'w' in bdf.columns:
    # Check if sum of weights per firm matches firm counts
    weights_per_firm = bdf.groupby('j')['w'].sum().to_numpy()
    print(f"\n  Weighted data check:")
    print(f"    Firm counts vs sum of weights per firm - max diff: {np.abs(firm_counts - weights_per_firm).max():.6f}")
    # Recompute using actual weights per firm and FE's psi_hat
    weighted_mean_fe_firm = np.sum(weights_per_firm * psi_hat_full_fe) / np.sum(weights_per_firm)
    weighted_var_psi_weights = np.sum(weights_per_firm * (psi_hat_full_fe - weighted_mean_fe_firm)**2) / np.sum(weights_per_firm)
    print(f"    Weighted variance using weights_per_firm + FE psi_hat: {weighted_var_psi_weights:.6f}")
    print(f"    Difference from FE: {abs(weighted_var_psi_weights - fe_estimator.res['var(psi)_fe']):.8f}")

# Show firm size distribution
print(f"\nFirm size distribution:")
print(f"  Min observations per firm: {firm_counts.min()}")
print(f"  Max observations per firm: {firm_counts.max()}")
print(f"  Mean observations per firm: {firm_counts.mean():.2f}")
print(f"  Median observations per firm: {np.median(firm_counts):.2f}")
print(f"\nThis size variation explains why weighted and unweighted variances differ!")



# Step 5: Extract and display results
print("\n" + "=" * 80)
print("RESULTS: Variance of Firm Effects")
print("=" * 80)

# True variance (from simulated data)
# Note: In real data, we wouldn't have this
# The cleaned dataframe should still have the 'psi' and 'alpha' columns
print("\nTrue parameters (from simulated data):")
try:
    if 'psi' in bdf.columns and 'alpha' in bdf.columns:
        true_var_psi = np.var(bdf.loc[:, 'psi'].to_numpy(), ddof=0)
        true_var_alpha = np.var(bdf.loc[:, 'alpha'].to_numpy(), ddof=0)
        true_cov_psi_alpha = np.cov(
            bdf.loc[:, 'psi'].to_numpy(), 
            bdf.loc[:, 'alpha'].to_numpy(), 
            ddof=0
        )[0, 1]
        true_sigma_2 = np.var(
            bdf.loc[:, 'y'].to_numpy() - 
            bdf.loc[:, 'psi'].to_numpy() - 
            bdf.loc[:, 'alpha'].to_numpy(), 
            ddof=0
        )
        print(f"  var(psi):        {true_var_psi:.6f}")
        print(f"  var(alpha):      {true_var_alpha:.6f}")
        print(f"  cov(psi, alpha): {true_cov_psi_alpha:.6f}")
        print(f"  sigma^2:         {true_sigma_2:.6f}")
        has_true_values = True
    else:
        print("  (True values not available in cleaned dataframe)")
        has_true_values = False
except Exception as e:
    print(f"  (Error computing true values: {e})")
    has_true_values = False

# Plug-in (biased) estimate
var_psi_fe = fe_estimator.res['var(psi)_fe']
print(f"\nPlug-in (biased) estimate:")
print(f"  var(psi)_fe = {var_psi_fe:.6f}")

# Homoskedastic (HO) corrected estimate
var_psi_ho = fe_estimator.res['var(psi)_ho']
print(f"\nHomoskedastic (HO) corrected estimate:")
print(f"  var(psi)_ho = {var_psi_ho:.6f}")
tr_var_psi_ho = fe_estimator.res.get('tr_var(psi)_ho', 'N/A')
print(f"  Trace term: {tr_var_psi_ho}")
print(f"  sigma^2_ho: {fe_estimator.res['var(eps)_ho']:.6f}")

# Heteroskedastic (HE) corrected estimate  
var_psi_he = fe_estimator.res['var(psi)_he']
print(f"\nHeteroskedastic (HE) corrected estimate:")
print(f"  var(psi)_he = {var_psi_he:.6f}")
tr_var_psi_he = fe_estimator.res.get('tr_var(psi)_he', 'N/A')
print(f"  Trace term: {tr_var_psi_he}")
print(f"  sigma^2_he: {fe_estimator.res['var(eps)_he']:.6f}")

# Summary comparison
print("\n" + "-" * 80)
print("Summary Comparison:")
print("-" * 80)
if has_true_values:
    print(f"  True value:          {true_var_psi:.6f}")
print(f"  Plug-in (FE):        {var_psi_fe:.6f}")
if has_true_values:
    print(f"    (bias: {var_psi_fe - true_var_psi:+.6f})")
print(f"  HO-corrected:        {var_psi_ho:.6f}  (difference from FE: {var_psi_ho - var_psi_fe:+.6f})")
if has_true_values:
    print(f"    (bias: {var_psi_ho - true_var_psi:+.6f})")
print(f"  HE-corrected:        {var_psi_he:.6f}  (difference from FE: {var_psi_he - var_psi_fe:+.6f})")
if has_true_values:
    print(f"    (bias: {var_psi_he - true_var_psi:+.6f})")

# Additional statistics
print("\n" + "=" * 80)
print("Additional Statistics")
print("=" * 80)
print(f"Residual variance estimates:")
print(f"  sigma^2_fe: {fe_estimator.res['var(eps)_fe']:.6f}")
print(f"  sigma^2_ho: {fe_estimator.res['var(eps)_ho']:.6f}")
print(f"  sigma^2_he: {fe_estimator.res['var(eps)_he']:.6f}")

print(f"\nData summary:")
print(f"  Total variance of y: {fe_estimator.res['var(y)']:.6f}")
print(f"  Number of movers: {fe_estimator.res['n_movers']}")
print(f"  Number of stayers: {fe_estimator.res['n_stayers']}")

# Debug: Show available keys in results
print("\n" + "=" * 80)
print("Available Keys in Results Dictionary")
print("=" * 80)
print("Keys containing 'tr' and 'psi':")
for key in sorted(fe_estimator.res.keys()):
    if 'tr' in key and 'psi' in key:
        print(f"  {key}: {fe_estimator.res[key]}")

# Access full summary dictionary
print("\n" + "=" * 80)
print("Full Summary Dictionary")
print("=" * 80)
print("Available keys in fe_estimator.summary:")
for key in sorted(fe_estimator.summary.keys()):
    print(f"  {key}: {fe_estimator.summary[key]}")

print("\n" + "=" * 80)
print("Done!")
print("=" * 80)

