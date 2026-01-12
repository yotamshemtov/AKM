"""
This script simulates data and shows how to estimate AKM style models of two-way fixed effects of worker and firm effects. 
We also show how to recover some of these estimates using the pytwoway package. 

This script:
1. Simulates a bipartite network (workers and firms) with known worker and firm effects
2. Estimates the variance of firm effects using the FE estimator
3. Applies both homoskedastic (HO) and heteroskedastic (HE/KSS) corrections
4. Compares the corrected estimates to the true variance

Required packages:
- numpy
- bipartitepandas
- pytwoway
"""


import numpy as np
import pandas as pd
import bipartitepandas as bpd
import pytwoway as tw
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, spilu

# Set random seed for reproducibility
rng = np.random.default_rng(42)

########################################################
### 1. Simulate data (using the pytwoway library) ###
########################################################
avg_firm_size = 10
param_n_workers = 1000000
# param_n_workers = 10000
sim_params = bpd.sim_params({
    'n_workers': param_n_workers,      # Number of workers
    'firm_size': avg_firm_size,        # Average firm size (affects number of observations)
    'p_move': 0.1,          # Probability of moving (affects mobility)
    'alpha_sig': 1.0,       # Standard deviation of worker effects
    'psi_sig': 1.5,         # Standard deviation of firm effects
    'nl': 20, # Number of worker types
    'nk': 20, # Number of firm types
    'w_sig': 0.8,           # Standard deviation of residuals (wages)
    'c_sort': 0.5,          # Sorting parameter: controls how workers are matched to firms based on types (higher = more sorting)
    'c_netw': 0.3,          # Network parameter: controls strength of network sorting in worker-firm matching (affects bipartite network structure)
    'c_sig': 1.0            # Additional variance/scaling parameter
})

sim_data = bpd.SimBipartite(sim_params).simulate(rng)

# collapse to firm-worker spells
data = sim_data.groupby(['i', 'j'])[['y', 'alpha', 'psi']].mean().reset_index()

print(f"   Simulated {len(data)} observations")
print(f"   Number of workers: {data['i'].nunique()}")
print(f"   Number of firms: {data['j'].nunique()}")

#######################################################################
### 2. Calculating the connected set and LOO connected set ###
#######################################################################
    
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
    largest_cset = data.loc[data.cset_size == data.cset_size.max()].reset_index(drop=True)
    
    return largest_cset

# Apply cset function to get largest connected component
_cset = cset(data[['i', 'j']].drop_duplicates(), i_label='i',j_label='j')
cset = data.merge(_cset, on=['i', 'j'], how='left', validate='m:1')
cset = cset.loc[cset['cset'].notnull()]
cset.drop(columns=['cset_size','cset'], inplace=True)

### 3. loo_cset ### 
clean_params = bpd.clean_params({
    'connectedness': 'leave_out_observation',  
    'drop_single_stayers': True,  
})

cset_loo = bpd.BipartiteDataFrame(data.copy(), log=False)
cset_loo = cset_loo.clean(clean_params)

###`To link back firm and worker effects to the raw data, we define the firm and worker IDs sequentially from 0 to n-1.
cset_loo['i_orig'] = cset_loo['i'].copy()
cset_loo['j_orig'] = cset_loo['j'].copy()
cset_loo['i']  = cset_loo.groupby('i', sort=False).grouper.group_info[0]
cset_loo['j']  = cset_loo.groupby('j', sort=False).grouper.group_info[0]
assert cset_loo['i'].max() + 1 == cset_loo['i'].nunique() # the first index is 0 so we need to add 1
assert cset_loo['j'].max() + 1 == cset_loo['j'].nunique()

cset_loo[['i', 'j', 'y']].to_pickle('/Users/shemtov/Dropbox/Teaching/Datasets/AKM/AKM_cset_loo_PS1.pkl')

########################################################
### 3. Estimating the worker and firm effects ###
########################################################

n_workers = cset_loo['i'].max() + 1
n_firms = cset_loo['j'].max() + 1
n_obs = int(cset_loo.shape[0])

# Construct sparse design matrix X = [I_workers | I_firms]
# X is (nobs x (n_workers + n_firms)) where each row has 1s in worker and firm columns
i_ind = sp.csc_matrix((np.ones(n_obs), (np.arange(n_obs), cset_loo['i'])), shape=(n_obs, n_workers))
j_ind = sp.csc_matrix((np.ones(n_obs), (np.arange(n_obs), cset_loo['j'])), shape=(n_obs, n_firms))
X = sp.hstack([ i_ind, j_ind[:, 1:] ], format='csc') # remove the first column of the firm indicator matrix as normaliztion 

XpX = X.T.dot(X)
# Convert XpX to CSC format (required for spilu, pyamg, and other pre-conditioner methods)
XpX = XpX.tocsc() if hasattr(XpX, 'tocsc') else sp.csc_matrix(XpX)

# Compute X'y: (n_workers + n_firms) x 1 vector of sums of y values for each worker/firm
Y = cset_loo['y'].values
Xy = X.T.dot(Y.reshape(-1, 1))

###### Solve the normal equations: (X'X) beta = X'y ####
# Option I: without a preconditioner
beta_hat, info = sp.linalg.minres(XpX, Xy, tol=1e-15, maxiter=10000)

# Option II: with a preconditioner available using standard libraries
# pyamg library is not avaiable in your work environment then you can use something like this::
# assume XpX is a scipy.sparse matrix
D = XpX.diagonal()
# avoid division by zero
D_inv = np.reciprocal(D, where=(D!=0))
def apply_jacobi(x):
    return D_inv * x

M = LinearOperator(XpX.shape, matvec=apply_jacobi)
beta_hat, info = sp.linalg.minres(XpX, Xy, tol=1e-15, maxiter=10000, M=M)

# Option III: with a preconditioner from pymag (if the library is available in your work environment)
import pyamg
ml = pyamg.smoothed_aggregation_solver(XpX)
M_x = lambda x: ml.aspreconditioner()(x)   # returns a function that approximates XpX^{-1}x
M = LinearOperator(XpX.shape, matvec=M_x)
beta_hat, info = sp.linalg.minres(XpX, Xy, tol=1e-15, maxiter=10000, M=M)


########################################################
### 5. Some descriptives ###
########################################################

# Merge back firm effects to the data
_tmp = pd.DataFrame({
    'j': np.arange(n_firms),
    'psi_hat': np.append(0, beta_hat[n_workers:])
})
cset_loo = cset_loo.merge(_tmp, on=['j'], how='left', validate='m:1')

_tmp = pd.DataFrame({
    'i': np.arange(n_workers),
    'alpha_hat': beta_hat[0:n_workers]
})
cset_loo = cset_loo.merge(_tmp, on=['i'], how='left', validate='m:1')


# Calculate the number of movers at each firm
cset_loo['mover'] = cset_loo.groupby('i')['j'].transform('nunique') > 1
cset_loo['movers_firm'] = cset_loo.groupby('j')['mover'].transform('sum')

# How is the volatility of firm effects relates to the number of movers at the firm?
import matplotlib.pyplot as plt
dp = cset_loo.groupby('movers_firm')[['psi_hat','psi']].std().reset_index()
dp = dp.merge(
    cset_loo.groupby('movers_firm')['j'].nunique().reset_index(), 
    on='movers_firm', how='left', suffixes=('', '_n_firms')
)

# Linear fit of the volatility of firm effects on the number of movers at the firm
import statsmodels.api as sm
import statsmodels.formula.api as smf
# Use patsy formula interface: psi_hat ~ movers_firm
# Use the count of unique firms in each group as weights
model = smf.wls(formula='psi_hat ~ movers_firm', data=dp, weights=dp['j'])
results = model.fit()
print(results.summary())

# Linear fit of volatility of psi on movers_firm
model_psi = smf.wls(formula='psi ~ movers_firm', data=dp, weights=dp['j'])
results_psi = model_psi.fit()


# Let the number of unique firms ("j") dictate marker shade (darker = more firms) via cmap
norm = plt.Normalize(dp['j'].min(), dp['j'].max())
alpha_values = norm(dp['j'])  # produce a normalized [0,1] vector as alpha

# Figure 1: Original plot (as is)
plt.figure(figsize=(8, 6))
plt.scatter(dp['movers_firm'], dp['psi_hat'], color='blue', s=60, edgecolor='k', alpha=alpha_values)
plt.plot(
    dp['movers_firm'], 
    results.predict(dp), 
    color='black', 
    linewidth=2, 
    linestyle='--',
    label='Fitted (psi_hat)'
)
plt.xlabel('Number of movers at the firm')
plt.ylabel('Volatility of firm effects')
# Add textbox with slope coef and SE in the top right
slope = results.params['movers_firm']
se = results.bse['movers_firm']
plt.gca().text(
    0.98, 0.98, 
    f"Slope: {slope:.3g}\nSE: {se:.3g}", 
    transform=plt.gca().transAxes, 
    fontsize=11, 
    verticalalignment='top', 
    horizontalalignment='right',
    bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.4')
)
plt.legend()
plt.title('Volatility of Firm Effects vs Number of Movers')
plt.tight_layout()
plt.show()

# Figure 2: With green square markers for std of psi and fitted line
plt.figure(figsize=(8, 6))
plt.scatter(dp['movers_firm'], dp['psi_hat'], color='blue', s=60, edgecolor='k', alpha=alpha_values, label='Volatility (psi_hat)')
plt.plot(
    dp['movers_firm'], 
    results.predict(dp), 
    color='black', 
    linewidth=2, 
    linestyle='--',
    label='Fitted (psi_hat)'
)
# Add green square markers for std of psi (from dp) with same alpha shading as blue circles
plt.scatter(
    dp['movers_firm'], 
    dp['psi'], 
    color='green', 
    marker='s', 
    s=80, 
    edgecolor='k', 
    linewidth=1.5,
    alpha=alpha_values,  # Use same alpha shading as blue circles
    label='Volatility (psi)',
    zorder=5
)
# Add green dashed line for fitted psi
plt.plot(
    dp['movers_firm'], 
    results_psi.predict(dp), 
    color='green', 
    linewidth=2, 
    linestyle='--',
    label='Fitted (psi)',
    zorder=4
)
plt.xlabel('Number of movers at the firm')
plt.ylabel('Firm effects')
# Add textbox with both slopes
slope_psi = results_psi.params['movers_firm']
se_psi = results_psi.bse['movers_firm']
plt.gca().text(
    0.98, 0.98, 
    f"Slope (psi_hat): {slope:.3g}\nSE: {se:.3g}\n\nSlope (psi): {slope_psi:.3g}\nSE: {se_psi:.3g}", 
    transform=plt.gca().transAxes, 
    fontsize=10, 
    verticalalignment='top', 
    horizontalalignment='right',
    bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.4')
)
plt.legend(loc='best')
plt.title('Firm Effects vs Number of Movers (with psi)')
plt.tight_layout()
plt.show()

##############################################################################
### 6. Estimating the variance of firm effects using pytwoway for reference###
##############################################################################

# This will be for reference and comparisons
# Estimate the variance of firm effects using the FE estimator
fe_params = tw.fe_params({
    'ho': True,
    'he': True,
    'ncore': 4,
    'ndraw_lev_he': 1000,  # Must be multiple of ncore (4)
})
fe_estimator = tw.FEEstimator(cset_loo, fe_params)
fe_estimator.fit(rng)
print("Variance of firm effects (FE):", fe_estimator.res['var(psi)_fe'])
print("Variance of firm effects (HO):", fe_estimator.res['var(psi)_ho'])
print("Variance of firm effects (HE):", fe_estimator.res['var(psi)_he'])

########################################################################################### ###
### 7. Calculate the weighting matrix Q for the variance of workers, firm, and covariances  ###
########################################################################################### ###

# Set vectors of worker and firm effects (for checks)
psi_hat = beta_hat[n_workers:]
psi_hat = psi_hat - psi_hat.mean()
alpha_hat = beta_hat[0:n_workers]
alpha_hat = alpha_hat - alpha_hat.mean()
beta_hat_recentered = np.append(alpha_hat, psi_hat)

n_xpx = XpX.shape[0]  # Should be n_workers + n_firms - 1
n_workers_xpx = n_workers  # Number of worker columns in XpX
n_firms_xpx = n_firms - 1  # Number of firm columns in XpX (excluding firm 0)

# Set matrices of zeros
zero_top_left = sp.csc_matrix((n_workers_xpx, n_workers_xpx))
zero_top_right = sp.csc_matrix((n_workers_xpx, n_firms_xpx))
zero_bottom_left = sp.csc_matrix((n_firms_xpx, n_workers_xpx))
zero_bottom_right = sp.csc_matrix((n_firms_xpx, n_firms_xpx))

Q_firms_variance = sp.bmat([[zero_top_left, zero_top_right],
                 [zero_bottom_left, j_ind[:,1:].T.dot(j_ind[:,1:]/n_obs )]], format='csc')

Q_worker_variance = sp.bmat(
    [
        [i_ind.T.dot(i_ind / n_obs), zero_top_right],
        [zero_bottom_left, zero_bottom_right]
    ],
    format='csc'
)

# Covariance matrix for worker and firm effects
# Since both are centered (mean zero), cov(alpha, psi) = E[alpha * psi]
# Q matrix structure: [[0, W^T @ J / n], [J^T @ W / n, 0]]
# where W is worker indicator matrix and J is firm indicator matrix
Q_worker_firm_covariance = sp.bmat(
    [
        [zero_top_left, 0.5*(1.0 / n_obs) * i_ind.T.dot(j_ind[:, 1:])],  # Top-right: worker-firm
        [0.5*(1.0 / n_obs) * j_ind[:, 1:].T.dot(i_ind), zero_bottom_right]  # Bottom-left: firm-worker (transpose)
    ],
    format='csc'
)

print("Variance of firm effects (no correction):", beta_hat_recentered.T.dot(Q_firms_variance.dot(beta_hat_recentered)))
print("validate by comparing to observation weighted by merging to the original data:", cset_loo.psi_hat.var())

print("Variance of workers effects (no correction):", beta_hat_recentered.T.dot(Q_worker_variance.dot(beta_hat_recentered)))
print("validate by comparing to observation weighted by merging to the original data:", cset_loo.alpha_hat.var())

print("Covariance of firm and workers effects (no correction):", beta_hat_recentered.T.dot(Q_worker_firm_covariance.dot(beta_hat_recentered)))
print("validate by comparing to observation weighted by merging to the original data:", cset_loo[['alpha_hat','psi_hat']].cov().values[0,1])



##########################################################################
### 7. Estimating the variance of firm effects using the HO correction ###
##########################################################################

# Calculate the residuals and the variance
resids = Y - X.dot(beta_hat)
sigma_homoskedastic_correction = np.sum(resids**2) / (n_obs - n_workers - n_firms)

Q_matrix = Q_firms_variance

### Now HO correction using random vectors
# We need to calculate Trace(XpX^{-1}.dot(Q_psi))
# one option is exact calculation: sp.linalg.inv(XpX).dot(Q_psi) and then taking the trace.
# Another is to Use Hutchinson's estimator. Specifically:
num_p = 30
Hutchinson_ests = np.zeros(num_p)
for p in range(num_p):
    print(f"p = {p}")
    # Draw random a vector of i.i.d. Rademacher random variables denoted as "r"
    r = rng.choice([-1.0, 1.0], size=beta_hat_recentered.shape[0])
    # Compute the Hutchinson's estimator: E[r^T.XpX^{-1}.r]
    # Solve the linear system of equations:
    Qr = Q_matrix.dot(r)
    # nu is the solution to the linear system of equations: XpX.dot(nu) = Qr and equals to XpX^{-1}.dot(Qr)
    nu, info = sp.linalg.minres(XpX, Qr, tol=1e-15, maxiter=10000, M=M)
    Hutchinson_ests[p] = r.T.dot(nu)
    print(f"Hutchinson's estimator = {Hutchinson_ests[p]}")

Hutchinson_estimator_mean = np.mean(Hutchinson_ests)
print(f"Uncorrected = {beta_hat_recentered.T.dot(Q_matrix.dot(beta_hat_recentered))}")
print(f"HO corrected = {beta_hat_recentered.T.dot(Q_matrix.dot(beta_hat_recentered)) - sigma_homoskedastic_correction*Hutchinson_estimator_mean}")

# check convergence of the Hutchinson's estimator
avg_hutchinson = np.cumsum(Hutchinson_ests) / np.arange(1, num_p + 1)
iterations = np.arange(1, num_p + 1)
plt.figure(figsize=(8, 6))
plt.plot(iterations, avg_hutchinson, linewidth=2, label='Cumulative average')
plt.axhline(y=Hutchinson_estimator_mean, color='red', linestyle='--', linewidth=2, label=f'Overall mean: {Hutchinson_estimator_mean:.6f}')
plt.xlabel('Number of iterations')
plt.ylabel('Hutchinson estimator')
plt.title('Convergence of Hutchinson Estimator')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

##########################################################################
### 8A. Estimating the variance of firm effects using the HE correction ###
# Part A:  Calculate simga_i^2 by approximating P_ii (diagonal of projection matrix)
##########################################################################

num_p_he = 500  # Number of random draws for JL approximation
P_ii = np.zeros((n_obs, num_p_he))  # Initialize P_ii array (one per observation)
share_negative_sigma = np.zeros(num_p_he)
print(f"\nComputing P_ii using Johnson-Lindenstrauss approximation with {num_p_he} draws...")

for p in range(num_p_he):
    if (p + 1) % 10 == 0:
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

    share_negative_sigma[p] = (Y * resids/(1-P_ii[:,:p].mean(axis=1) ) < 0).mean()
    print(f"Number of negative sigma_i^2: {share_negative_sigma[p]}")

# Average over draws
P_ii_approx = P_ii.mean(axis=1) 

print(f"P_ii computed. Range: [{P_ii_approx.min():.6f}, {P_ii_approx.max():.6f}]")

# track convergence:
max_pii_iterations = np.zeros(num_p_he)
mean_pii_iterations = np.zeros(num_p_he)
std_pii_iterations = np.zeros(num_p_he)
one_percent_pii_iterations = np.zeros(num_p_he)
for l in range(1, num_p_he + 1):  # Start from 1 to avoid empty array when l=0
    # Compute mean once and reuse
    pii_mean = P_ii[:, 0:l].mean(axis=1)
    
    max_pii_iterations[l-1] = pii_mean.max()
    mean_pii_iterations[l-1] = pii_mean.mean()
    std_pii_iterations[l-1] = pii_mean.std()
    
    # Get the mean of values above the 99th percentile (top 1%)
    percentile_99 = np.percentile(pii_mean, 99)
    top_1_percent = pii_mean[pii_mean > percentile_99]
    if len(top_1_percent) > 0:
        one_percent_pii_iterations[l-1] = top_1_percent.mean()
    else:
        one_percent_pii_iterations[l-1] = percentile_99  # Fallback to percentile if no values above

# Create figure with 4 subplots for max, mean, std, and 1% of P_ii
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()  # Flatten the 2D array to 1D for easier indexing
iterations = np.arange(1, num_p_he + 1)

# Panel 1: Max P_ii
axes[0].plot(iterations, max_pii_iterations, linewidth=2, label='Max P_ii', color='blue')
axes[0].set_xlabel('Number of iterations')
axes[0].set_ylabel('Max P_ii')
axes[0].set_title('Convergence of Max P_ii')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Panel 2: Mean P_ii
axes[1].plot(iterations, mean_pii_iterations, linewidth=2, label='Mean P_ii', color='green')
axes[1].set_xlabel('Number of iterations')
axes[1].set_ylabel('Mean P_ii')
axes[1].set_title('Convergence of Mean P_ii')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# Panel 3: Std P_ii
axes[2].plot(iterations, std_pii_iterations, linewidth=2, label='Std P_ii', color='red')
axes[2].set_xlabel('Number of iterations')
axes[2].set_ylabel('Std P_ii')
axes[2].set_title('Convergence of Std P_ii')
axes[2].legend()
axes[2].grid(True, alpha=0.3)

# Panel 4: 1% P_ii
axes[3].plot(iterations, one_percent_pii_iterations, linewidth=2, label='1% P_ii', color='purple')
axes[3].set_xlabel('Number of iterations')
axes[3].set_ylabel('1% P_ii')
axes[3].set_title('Convergence of 1% P_ii')
axes[3].legend()
axes[3].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Check the share of negative sigma_i^2
plt.figure(figsize=(8, 6))
plt.plot(share_negative_sigma, linewidth=2, label='Share of negative sigma_i^2')
plt.xlabel('Number of iterations')
plt.ylabel('Share of negative sigma_i^2')
plt.title('Share of negative sigma_i^2')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


# P_ii_exact = X.dot(sp.linalg.inv(XpX)).dot(X.T)
# P_ii_exact = P_ii_exact.diagonal()

### Now variance of each observation using HE estimates
sigma_squared_he_i =  Y * resids/(1-P_ii_approx)
Omega_he = sp.diags(sigma_squared_he_i)

# Create indicator for negative sigma_i^2
neg_sigma = (sigma_squared_he_i < 0).astype(int)

# Create dataframe for regression analysis
reg_data = pd.DataFrame({
    'neg': neg_sigma,
    'P_ii_approx': P_ii_approx
})

# Regress negative sigma indicator on P_ii_approx
model_neg = smf.wls(formula='neg ~ P_ii_approx', data=reg_data, weights=np.ones(len(reg_data)))
results_neg = model_neg.fit()
print("\n" + "="*80)
print("Regression: Negative sigma_i^2 indicator on P_ii_approx")
print("="*80)
print(results_neg.summary())



##########################################################################
### 8B. Estimating the variance of firm effects using the HE correction ###
# Part B:  Approximate trace using Hutchinson's estimator of the trace.
##########################################################################

Xt_Omega = X.T.dot(Omega_he)

num_p_he_trace = 50  # Number of random draws for JL approximation
trace_he_ests = np.zeros(num_p_he_trace)
for p in range(num_p_he_trace):
    if (p + 1) % 2 == 0:
        print(f"  Draw {p + 1}/{num_p_he_trace}")
    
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
print(f"Trace of HE corrected variance = {beta_hat_recentered.T.dot(Q_matrix.dot(beta_hat_recentered)) - trace_he_approx}")

# check convergence of the Hutchinson's estimator
avg_hutchinson = np.cumsum(trace_he_ests) / np.arange(1, num_p_he_trace + 1)
iterations = np.arange(1, num_p_he_trace + 1)

# Compute Monte Carlo Standard Error (MCSE) for each iteration
# MCSE_i = std(estimates[0:i+1]) / sqrt(i+1)
mcse = np.zeros(num_p_he_trace)
for i in range(num_p_he_trace):
    mcse[i] = np.std(trace_he_ests[0:i+1]) / np.sqrt(i + 1)

fig, ax1 = plt.subplots(figsize=(10, 6))

# Left y-axis: Cumulative average
ax1.plot(iterations, avg_hutchinson, linewidth=2, label='Cumulative average', color='blue')
ax1.axhline(y=trace_he_approx, color='red', linestyle='--', linewidth=2, label=f'Overall mean: {trace_he_approx:.6f}')
ax1.set_xlabel('Number of iterations')
ax1.set_ylabel('Hutchinson estimator', color='blue')
ax1.tick_params(axis='y', labelcolor='blue')
ax1.grid(True, alpha=0.3)

# Right y-axis: MCSE
ax2 = ax1.twinx()
ax2.plot(iterations, mcse, linewidth=2, label=f'MCSE: {mcse[-1]:.6f}', color='green', linestyle=':')
ax2.set_ylabel('Monte Carlo Standard Error (MCSE)', color='green')
ax2.tick_params(axis='y', labelcolor='green')

# Combine legends from both axes
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='best')

plt.title('Convergence of Hutchinson Estimator with MCSE')
plt.tight_layout()
plt.show()

##########################################################################
### 10. Huber-White SE ###
##########################################################################

#### Objective: Diagonal of XpX^{-1} @ X' @ Omega_HW @ X @ XpX^{-1}
# This is the Huber-White (sandwich) variance-covariance matrix
# We'll compute the diagonal using Hutchinson's estimator (similar to P_ii approximation)

n_params = XpX.shape[0]
num_diag_draws = 200  # Number of random draws for diagonal approximation (increased from 10)
# NOTE: With too few draws, Hutchinson estimator can produce negative diagonal estimates
# The diagonal of a variance-covariance matrix should be non-negative, but the estimator
# is an approximation that requires many draws to converge

# Initialize array to accumulate diagonal estimates (one per parameter)
SE_HW_ests = np.zeros((n_params, num_diag_draws))
SE_KSS_ests = np.zeros((n_params, num_diag_draws))

print(f"\nComputing diagonal of Huber-White SE matrix using Hutchinson approximation with {num_diag_draws} draws...")
print("NOTE: This may take a while. Negative SEs can occur with insufficient draws.")

for p in range(num_diag_draws):
    if (p + 1) % 2 == 0:
        print(f"  Draw {p + 1}/{num_diag_draws}")
    
    # Draw random Rademacher vector of length n_params (parameter-level, not observation-level!)
    # r is correct - Rademacher variables (-1, 1) are the standard choice for Hutchinson estimator
    r = rng.choice([-1.0, 1.0], size=n_params)
    
    # Compute A @ r where A = XpX^{-1} @ X' @ Omega_HW @ X @ XpX^{-1}
    # Step 1: Solve XpX @ u = r to get u = XpX^{-1} @ r
    u, info = sp.linalg.minres(XpX, r, tol=1e-15, maxiter=10000, M=M)
    if info != 0:
        print(f"Warning: MINRES did not converge for draw {p}, info={info}")
    
    # Step 2: Compute v = X @ u (observation-level)
    v = X @ u  # Shape: (n_obs,)
    
    # Step 3: Compute w = Omega_HW @ v = resids^2 * v (element-wise multiply)
    # Efficient: scale v by resids**2 (no need to form full diagonal matrix)
    w_HW = resids**2 * v  # Shape: (n_obs,)
    w_KSS = sigma_squared_he_i * v  # Shape: (n_obs,)
    # Step 4: Compute y = X' @ w (back to parameter-level)
    meat_1bread_HW = X.T @ w_HW  # Shape: (n_params,)
    meat_1bread_KSS = X.T @ w_KSS  # Shape: (n_params,)
    
    # Step 5: Solve XpX @ z = y to get z = XpX^{-1} @ y = XpX^{-1} @ X' @ Omega_HW @ X @ XpX^{-1} @ r
    z_HW, info = sp.linalg.minres(XpX, meat_1bread_HW, tol=1e-15, maxiter=10000, M=M)
    z_KSS, info = sp.linalg.minres(XpX, meat_1bread_KSS, tol=1e-15, maxiter=10000, M=M)
    if info != 0:
        print(f"Warning: MINRES did not converge for draw {p} (second solve), info={info}")
    
    # Step 6: Hutchinson's estimator for diagonal: diag(A)[i] ≈ mean(r[i] * (A @ r)[i])
    # This is correct: r[i] * (A @ r)[i] = r[i] * z_HW[i]
    SE_HW_ests[:, p] = r * z_HW
    SE_KSS_ests[:, p] = r * z_KSS


# Plot convergence of the share of negative variance estimates over the iterations
share_neg_convergence = np.zeros(num_diag_draws)
sd_variance_convergence = np.zeros(num_diag_draws)
for i in range(num_diag_draws):
    # At draw i, average across all draws up to and including i
    # (n_params, i+1); then flatten, compute share negative
    diag_vals = SE_KSS_ests[:, :i+1].mean(axis=1)
    share_neg_convergence[i] = np.mean(diag_vals < 0)
    # SD of variance estimates across parameters at iteration i
    sd_variance_convergence[i] = np.std(diag_vals)

final_share_neg = share_neg_convergence[-1]
final_sd_variance = sd_variance_convergence[-1]
iterations = np.arange(1, num_diag_draws+1)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Panel 1: Share of negative variance estimates
ax1.plot(iterations, share_neg_convergence, label='Cumulative share negative', linewidth=2)
ax1.axhline(y=final_share_neg, color='red', linestyle=':', linewidth=2, label=f'Final share: {final_share_neg:.2%}')
ax1.set_xlabel('Number of Hutchinson draws')
ax1.set_ylabel('Share of negative variance estimates (KSS)')
ax1.set_title('Convergence of Negative Variance Estimates (KSS)')
ax1.legend()
ax1.grid(alpha=0.3)

# Panel 2: SD of variance estimates
ax2.plot(iterations, sd_variance_convergence, label='SD of variance estimates', linewidth=2, color='green')
ax2.axhline(y=final_sd_variance, color='red', linestyle=':', linewidth=2, label=f'Final SD: {final_sd_variance:.6f}')
ax2.set_xlabel('Number of Hutchinson draws')
ax2.set_ylabel('Standard deviation of variance estimates (KSS)')
ax2.set_title('Convergence of SD of Variance Estimates (KSS)')
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.show()


# Average over draws to get diagonal estimates
SE_HW = SE_HW_ests.mean(axis=1)  # Shape: (n_params,)
SE_KSS = SE_KSS_ests.mean(axis=1)  # Shape: (n_params,)

print(f"Diagonal SE computed. Range: [{SE_HW.min():.6f}, {SE_HW.max():.6f}]")
print(f"Standard errors (first 10 parameters): {np.sqrt(SE_HW[:10])}")
print(f"Diagonal SE computed. Range: [{SE_KSS.min():.6f}, {SE_KSS.max():.6f}]")
print(f"Standard errors (first 10 parameters): {np.sqrt(SE_KSS[:10])}")


plt.figure(figsize=(7, 7))

# Directly use SE_HW and SE_KSS (no sqrt)
x = SE_HW
y = SE_KSS

# Highlight observations that are negative in either set of SEs
negative_mask = (x < 0) | (y < 0)
positive_mask = ~negative_mask

# Plot "normal" points
plt.scatter(
    x[positive_mask], y[positive_mask], 
    color='blue', s=45, edgecolors='k', alpha=0.7, label='Parameters'
)
# Highlight negative ones in red
if negative_mask.any():
    plt.scatter(
        x[negative_mask], y[negative_mask], 
        color='red', s=65, edgecolors='k', alpha=0.85, label='Negative estimate'
    )

# Find a reasonable axis range: focus on main mass, reduce outlier influence
x_q = np.nanpercentile(x, [1, 99])
y_q = np.nanpercentile(y, [1, 99])
lims = [
    min(x_q[0], y_q[0]),
    max(x_q[1], y_q[1])
]
pad = 0.05 * (lims[1] - lims[0])
lims[0] -= pad
lims[1] += pad

plt.plot(lims, lims, color='red', linestyle='--', linewidth=2, label='45 degree line (y=x)', zorder=1)

plt.xlabel('SE (Huber-White)', fontsize=12)
plt.ylabel('SE (KSS)', fontsize=12)
plt.title('Comparison of Standard Errors\n(Huber-White vs. KSS)', fontsize=14)
plt.legend(loc="upper left", fontsize=11)

# Compute and report the share of times the KSS SE is larger than HW SE
valid_mask = ~np.isnan(x) & ~np.isnan(y)
if valid_mask.any():
    share_kss_greater = np.mean(y[valid_mask] > x[valid_mask])
else:
    share_kss_greater = np.nan

# Add box with report
plt.gca().text(
    0.98, 0.02,
    f"Share with KSS > HW:\n{share_kss_greater:.3%}",
    transform=plt.gca().transAxes,
    fontsize=11,
    verticalalignment="bottom",
    horizontalalignment="right",
    bbox=dict(facecolor='white', edgecolor='black', boxstyle='round,pad=0.4')
)

plt.grid(True, linestyle=":", alpha=0.3)
plt.xlim(lims)
plt.ylim(lims)
plt.tight_layout()
plt.show()


