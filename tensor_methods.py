"""Educational CP-ALS and SVD, refactored from Jason Perez's numerical tools."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class CPResult:
    factors: list[np.ndarray]
    weights: np.ndarray
    relative_error: float
    iterations: int
    converged: bool

    @property
    def rank(self):
        return len(self.weights)


def _array(value, *, matrix=False):
    data = np.asarray(value)
    data = data.astype(np.complex128 if np.iscomplexobj(data) else np.float64)
    if data.ndim < 2 or (matrix and data.ndim != 2) or 0 in data.shape:
        raise ValueError("Use a nonempty matrix" if matrix else "Use a nonempty tensor of order at least two")
    if not np.isfinite(data).all():
        raise ValueError("Entries must be finite")
    return data


def khatri_rao(matrices):
    if not matrices:
        raise ValueError("At least one matrix is required")
    result = matrices[0]
    for matrix in matrices[1:]:
        result = np.einsum("ik,jk->ijk", result, matrix).reshape(-1, result.shape[1])
    return result


def reconstruct(factors, weights=None):
    if len(factors) < 2 or any(f.ndim != 2 for f in factors):
        raise ValueError("At least two factor matrices are required")
    rank = factors[0].shape[1]
    if any(f.shape[1] != rank for f in factors):
        raise ValueError("All factors must have equal column counts")
    weights = np.ones(rank) if weights is None else np.asarray(weights)
    if weights.shape != (rank,):
        raise ValueError("One weight per component is required")
    result = np.zeros(tuple(f.shape[0] for f in factors), dtype=np.result_type(*factors,weights))
    for column in range(rank):
        term = factors[0][:,column]
        for factor in factors[1:]:
            term = np.multiply.outer(term, factor[:,column])
        result += weights[column] * term
    return result


def initialize(tensor, rank, rng):
    """Use available HOSVD columns and seeded extra columns when rank is larger."""
    factors = []
    for mode, size in enumerate(tensor.shape):
        unfold = np.moveaxis(tensor,mode,0).reshape(size,-1)
        u,_,_ = np.linalg.svd(unfold,full_matrices=False)
        factor = rng.normal(size=(size,rank)).astype(tensor.dtype)
        if np.iscomplexobj(tensor):
            factor += 1j * rng.normal(size=factor.shape)
        available = min(rank,u.shape[1])
        factor[:,:available] = u[:,:available]
        factors.append(factor)
    return factors


def _normalized(factors):
    copied = [f.copy() for f in factors]
    weights = np.ones(copied[0].shape[1], dtype=float)
    for factor in copied:
        norms = np.linalg.norm(factor,axis=0)
        weights *= norms
        factor /= np.where(norms > 0,norms,1)
    return copied,weights


def cp_als(value, rank, *, max_iter=200, tol=1e-8, seed=42):
    """Fit a requested CP rank by alternating complex-aware least squares.

    A small residual is not a proof of minimum tensor rank. Returns the best
    observed iterate and a convergence flag; inputs are never modified.
    """
    tensor = _array(value)
    if not isinstance(rank,int) or isinstance(rank,bool) or rank < 1:
        raise ValueError("rank must be a positive integer")
    if not isinstance(max_iter,int) or isinstance(max_iter,bool) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("tol must be finite and nonnegative")
    norm = np.linalg.norm(tensor)
    if not np.isfinite(norm):
        raise ValueError("Tensor norm overflowed; rescale the input")
    if norm == 0:
        return CPResult([np.zeros((d,rank),dtype=tensor.dtype) for d in tensor.shape],np.zeros(rank),0.,0,True)
    factors = initialize(tensor,rank,np.random.default_rng(seed))
    best_error, best_factors = float("inf"), None
    for iteration in range(1,max_iter+1):
        for mode,size in enumerate(tensor.shape):
            kr = khatri_rao([f for i,f in enumerate(factors) if i != mode])
            unfold = np.moveaxis(tensor,mode,0).reshape(size,-1)
            factors[mode] = np.linalg.lstsq(kr,unfold.T,rcond=None)[0].T
        error = float(np.linalg.norm(tensor-reconstruct(factors))/norm)
        if not np.isfinite(error):
            raise FloatingPointError("ALS produced a nonfinite residual; rescale or change initialization")
        if error < best_error:
            best_error,best_factors = error,[f.copy() for f in factors]
        if error <= tol:
            break
    normalized,weights = _normalized(best_factors)
    return CPResult(normalized,weights,best_error,iteration,best_error<=tol)


def rank_search(value, max_rank=4, *, max_iter=200, tol=1e-8, seed=42, restarts=2):
    """Try increasing ranks; retain the best residual if no trial meets tolerance."""
    if not isinstance(max_rank,int) or isinstance(max_rank,bool) or max_rank < 1:
        raise ValueError("max_rank must be positive")
    if not isinstance(restarts,int) or isinstance(restarts,bool) or restarts < 1:
        raise ValueError("restarts must be positive")
    best, history = None,[]
    for rank in range(1,max_rank+1):
        for restart in range(restarts):
            result = cp_als(value,rank,max_iter=max_iter,tol=tol,seed=seed+rank*100+restart)
            history.append({"rank":rank,"restart":restart,"relative_error":result.relative_error,"converged":result.converged})
            if best is None or result.relative_error < best.relative_error:
                best=result
        if best.converged:
            break
    return best,history


def svd(value):
    """Reduced SVD. NumPy's last factor is V-conjugate-transpose for complex inputs."""
    return np.linalg.svd(_array(value,matrix=True),full_matrices=False)


def main():
    tensor = np.einsum("i,j,k->ijk",[1.,-2.],[3.,.5],[2.,4.])
    result = cp_als(tensor,1)
    print(f"CP rank={result.rank}; relative error={result.relative_error:.3e}; converged={result.converged}")
    matrix = np.array([[3.,1.],[0.,2.],[1.,-1.]])
    u,s,vh = svd(matrix)
    print(f"SVD shape={matrix.shape}; reconstruction error={np.linalg.norm(matrix-(u*s)@vh):.3e}")
    if not result.converged or np.linalg.norm(matrix-(u*s)@vh)>1e-10:
        raise SystemExit("Numerical check failed")


if __name__ == "__main__":
    main()
