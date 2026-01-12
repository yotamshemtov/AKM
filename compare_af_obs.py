"""
Compare Af_obs and Af_obs2 to understand their mathematical relationship
and which is more consistent for calculating variance of firm effects.
"""
import numpy as np
import scipy.sparse as sp

# Create a simple example to understand the difference
n_obs = 10
n_firms = 4

# Create a simple j_ind matrix
# Let's say: firm 0 appears 3 times, firm 1 appears 4 times, firm 2 appears 2 times, firm 3 appears 1 time
j_indices = [0, 0, 0, 1, 1, 1, 1, 2, 2, 3]
j_ind = sp.csc_matrix((np.ones(n_obs), (np.arange(n_obs), j_indices)), shape=(n_obs, n_firms))

print("=" * 80)
print("COMPARING Af_obs vs Af_obs2")
print("=" * 80)

# Method 1: Af_obs2 (demeaned approach)
print("\n--- Method 1: Af_obs2 (demeaned approach) ---")
dbar = np.asarray(j_ind.mean(axis=0)).ravel()  # Mean of each column
print(f"dbar (mean of each column) = {dbar}")
print(f"dbar = firm_counts / n_obs = {np.asarray(j_ind.sum(axis=0)).ravel() / n_obs}")

dmean = j_ind[:, 1:] - dbar[1:]  # Demeaned (excluding first firm)
print(f"\ndmean shape: {dmean.shape}")
print(f"dmean (first few rows, dense):\n{dmean[:5, :].toarray()}")

Af_obs2 = dmean.T.dot(dmean) / n_obs
print(f"\nAf_obs2 shape: {Af_obs2.shape}")
print(f"Af_obs2 (dense):\n{Af_obs2.toarray()}")

# Method 2: Af_obs (firm counts approach)
print("\n--- Method 2: Af_obs (firm counts approach) ---")
firm_counts = np.asarray(j_ind.sum(axis=0)).ravel()
print(f"firm_counts = {firm_counts}")

Af_obs = sp.diags(firm_counts / n_obs) - (1.0 / (n_obs**2)) * sp.csr_matrix(np.outer(firm_counts, firm_counts))
print(f"\nAf_obs shape: {Af_obs.shape}")
print(f"Af_obs (dense):\n{Af_obs.toarray()}")

# Compare the two (excluding first row/column for firm 0)
print("\n--- Comparison (excluding first firm) ---")
Af_obs2_subset = Af_obs2.toarray()
Af_obs_subset = Af_obs[1:, 1:].toarray()

print(f"\nAf_obs2[1:, 1:] (demeaned, excluding firm 0):\n{Af_obs2_subset}")
print(f"\nAf_obs[1:, 1:] (firm counts, excluding firm 0):\n{Af_obs_subset}")
print(f"\nDifference (Af_obs2 - Af_obs):\n{Af_obs2_subset - Af_obs_subset}")
print(f"\nMax absolute difference: {np.max(np.abs(Af_obs2_subset - Af_obs_subset))}")

# Mathematical analysis
print("\n" + "=" * 80)
print("MATHEMATICAL ANALYSIS")
print("=" * 80)

print("\nAf_obs2 formula:")
print("  Af_obs2 = (1/n) * (J - mean(J))^T * (J - mean(J))")
print("  where J is the firm indicator matrix, mean(J) is column-wise mean")

print("\nAf_obs formula:")
print("  Af_obs = diag(n_j/n) - (1/n^2) * outer(n_j, n_j)")
print("  where n_j is the count of observations for firm j")

print("\nKey difference:")
print("  - Af_obs2: Computes covariance matrix of demeaned firm indicators")
print("  - Af_obs: Computes variance-covariance using firm proportions")
print("  - They should be mathematically equivalent!")

# Verify equivalence mathematically
print("\n" + "=" * 80)
print("VERIFICATION")
print("=" * 80)

# For Af_obs2: (1/n) * (J - μ)^T * (J - μ)
# Element (i,j): (1/n) * sum_k (J_ki - μ_i) * (J_kj - μ_j)
#              = (1/n) * sum_k (J_ki * J_kj - J_ki * μ_j - J_kj * μ_i + μ_i * μ_j)
#              = (1/n) * [sum_k J_ki * J_kj - n_j * μ_i - n_i * μ_j + n * μ_i * μ_j]
#              = (1/n) * [n_ij - n_j * (n_i/n) - n_i * (n_j/n) + n * (n_i/n) * (n_j/n)]
#              = (1/n) * [n_ij - 2 * n_i * n_j / n + n_i * n_j / n]
#              = (1/n) * [n_ij - n_i * n_j / n]
#              = n_ij / n - n_i * n_j / n^2

# For diagonal (i=j): n_ii = n_i (firm i appears n_i times)
#   Af_obs2[i,i] = n_i / n - n_i^2 / n^2 = n_i/n - (n_i/n)^2

# For Af_obs: diag(n_i/n) - outer(n_i/n, n_j/n)
#   Af_obs[i,i] = n_i/n - (n_i/n)^2 = n_i/n - (n_i/n)^2
#   Af_obs[i,j] = 0 - (n_i/n) * (n_j/n) = -n_i * n_j / n^2

print("\nFor diagonal elements (i=j):")
print(f"  Af_obs2[i,i] = n_i/n - (n_i/n)^2")
print(f"  Af_obs[i,i] = n_i/n - (n_i/n)^2")
print("  → They match!")

print("\nFor off-diagonal elements (i≠j):")
print(f"  Af_obs2[i,j] = n_ij/n - n_i*n_j/n^2")
print(f"  Af_obs[i,j] = -n_i*n_j/n^2")
print("  → They differ! Af_obs2 includes n_ij (co-occurrence), Af_obs doesn't")

print("\n" + "=" * 80)
print("CONCLUSION")
print("=" * 80)
print("Af_obs2 is more accurate because it accounts for:")
print("  - Co-occurrence of firms (when same observation has multiple firms)")
print("  - However, in AKM models, each observation has exactly ONE firm")
print("  - So n_ij = 0 for i≠j, making them equivalent!")
print("\nFor variance of firm effects, both should give the same result")
print("when each observation belongs to exactly one firm (standard AKM case).")

