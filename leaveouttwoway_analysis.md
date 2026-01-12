# How LeaveOutTwoWay Computes the Weighting Matrix for Variance of Firm Effects

## Key Finding

LeaveOutTwoWay uses the **demeaned approach** (equivalent to `Af_obs2`), but computes it **implicitly** through matrix operations rather than explicitly constructing the Q matrix.

## Evidence from the Code

### 1. In `trace_Atilde_sqr.m` (lines 39-46)

```matlab
%Variance of firm effects
eff=F*coeff(N+1:N+J,1);  % F is firm indicator matrix, eff is firm effects per observation
if K>0
    A_b=[zeros(N,1); F'*(eff-mean(eff)); zeros(K,1)];
end
if K==0
    A_b=[zeros(N,1); F'*(eff-mean(eff))];
end
```

**Key operation**: `F'*(eff-mean(eff))`

This is equivalent to:
- `F' @ (eff - mean(eff))` 
- Which equals `(F - mean(F))' @ eff` (after algebraic manipulation)
- This is the **demeaned approach**!

### 2. In `eigAux.m` (line 30)

```matlab
abar=sum(a,1)'/(sqrt(NT));
```

Where `a = [sparse(NT,N) F sparse(NT,K)]` for variance of firm effects.

**Key operation**: `sum(a,1)'` computes column sums of `a`, which includes the firm indicator matrix `F`.

This computes:
- Column means of F: `sum(F,1)' / NT` = `firm_counts / NT`
- This is exactly what `dbar` is in your code!

### 3. In `leave_out_COMPLETE.m` (lines 943-946)

```matlab
A_b=[zeros(N,1); S'*F'*(fe-mean(fe)); zeros(K,1)];
```

Again using `F'*(fe-mean(fe))` - the demeaned approach.

## Mathematical Equivalence

LeaveOutTwoWay computes the variance as:

```
var(psi) = (1/NT) * (F' @ (eff - mean(eff)))^T @ (X'X)^{-1} @ (F' @ (eff - mean(eff)))
```

Which is equivalent to:

```
var(psi) = eff^T @ (F - mean(F))^T @ (F - mean(F)) @ eff / NT
         = eff^T @ Q @ eff
```

Where `Q = (1/NT) * (F - mean(F))^T @ (F - mean(F))`

This is **exactly** what `Af_obs2` computes!

## Comparison with Your Code

| LeaveOutTwoWay | Your Code (Af_obs2) |
|----------------|---------------------|
| `F'*(eff-mean(eff))` | `dmean.T.dot(dmean)` where `dmean = j_ind - dbar` |
| `sum(F,1)'/NT` (implicit) | `dbar = j_ind.mean(axis=0)` (explicit) |
| Computes Q implicitly | Computes Q explicitly |

## Conclusion

**LeaveOutTwoWay uses the same demeaned approach as `Af_obs2`**, but:
1. They compute it **implicitly** through operations like `F'*(eff-mean(eff))`
2. They avoid explicitly constructing the full Q matrix
3. This is more memory-efficient for large datasets

Your `Af_obs2` approach is **mathematically equivalent** and **correct**! The optimized version I provided earlier (that avoids creating dense `dmean`) follows the same spirit as LeaveOutTwoWay's approach.

