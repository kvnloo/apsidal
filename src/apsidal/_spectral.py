"""Cached spectral decomposition, matrix-free LD operators, and input validation utilities."""
from __future__ import annotations

import hashlib
from functools import lru_cache
import math
import os
import sys
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.linalg import blas, cholesky, eigh, solve_triangular
from scipy.sparse.linalg import LinearOperator

from . import _native

_EIGH_CACHE_MAX_BYTES = 512 * 1024 * 1024  # 512 MiB byte budget
_EIGH_CACHE_BYTES = 0
_EIGH_CACHE: OrderedDict[tuple[Any, ...], tuple[int, "SpectralLD"]] = OrderedDict()
_EIGH_CACHE_LOCK = threading.Lock()

_DENSE_MAX_P = 32768
_SPARSE_MEM_SHARE = 0.25                  # Max share of measured available RAM for sparse Block-Krylov workspace
_SPARSE_DENSE_EIGH_MAX_BYTES = 64_000_000 # 64 MB dense eigh shortcut for scipy.sparse (exact algebraic equivalent)


def _available_memory_bytes() -> int:
    """Measure available RAM in bytes (Linux /proc/meminfo + cgroup + RLIMIT_AS, POSIX sysconf fallback)."""
    avail: int | None = None
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
                    break
    except OSError:
        pass
    for max_p, cur_p in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
        ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ):
        try:
            with open(max_p, "r", encoding="utf-8") as fh_max:
                raw_max = fh_max.read().strip()
            if raw_max.isdigit():
                lim = int(raw_max)
                if 0 < lim < (1 << 60):
                    with open(cur_p, "r", encoding="utf-8") as fh_cur:
                        cur = int(fh_cur.read().strip())
                    cg_avail = max(0, lim - cur)
                    avail = cg_avail if avail is None else min(avail, cg_avail)
                    break
        except OSError:
            continue
    try:
        import resource
        soft_as, _ = resource.getrlimit(resource.RLIMIT_AS)
        if 0 < soft_as < (1 << 60):
            avail = soft_as if avail is None else min(avail, soft_as)
    except (ImportError, OSError, ValueError, AttributeError):
        pass
    if avail is None:
        try:
            avail = int(os.sysconf("SC_AVPHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
        except (OSError, ValueError, AttributeError):
            avail = 4 * 1024 * 1024 * 1024
    return max(64 * 1024 * 1024, int(avail))


class FactoredLD:
    """Factored reference-panel LD representation R = X^T X / n_ref (unit diagonal).

    Parameters
    ----------
    X : array-like of shape (n_ref, p)
        Reference genotype/haplotype matrix whose polymorphic columns have unit
        mean-square (mean(X[:, j]^2) == 1 within 1e-3). Zero-variance columns
        (mean(X[:, j]^2) <= 1e-12) represent isolated/monomorphic variants with
        unit diagonal and zero off-diagonal correlation.
    """

    def __init__(self, X: np.ndarray) -> None:
        X_arr = np.ascontiguousarray(X, dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError(f"FactoredLD X must be 2D (n_ref, p), got shape {X_arr.shape}")
        n_ref, p = X_arr.shape
        if n_ref < 1 or p < 1:
            raise ValueError(f"FactoredLD X must be non-empty, got shape {X_arr.shape}")
        if not np.all(np.isfinite(X_arr)):
            raise ValueError("FactoredLD X contains non-finite values")
        col_var = np.sum(X_arr * X_arr, axis=0) / float(n_ref)
        zero_mask = col_var <= 1e-12
        nz = ~zero_mask
        if np.any(nz) and float(np.max(np.abs(col_var[nz] - 1.0))) > 1e-3:
            raise ValueError(
                "FactoredLD non-zero columns must have unit mean-square "
                "(max |mean(X[:, j]^2) - 1| > 1e-3)"
            )
        if np.any(zero_mask):
            X_arr = X_arr.copy()
            X_arr[:, zero_mask] = 0.0
            col_var = col_var.copy()
            col_var[zero_mask] = 0.0
        self.X = X_arr
        self.n_ref = int(n_ref)
        self.p = int(p)
        self.shape = (self.p, self.p)
        self.zero_mask = zero_mask
        self._col_var = col_var

    def rmatvec(self, v: np.ndarray) -> np.ndarray:
        v_arr = np.asarray(v, dtype=np.float64)
        out = (self.X.T @ (self.X @ v_arr)) / float(self.n_ref)
        if np.any(self.zero_mask):
            out[self.zero_mask] = v_arr[self.zero_mask]
        return out

    def rmatmat(self, V: np.ndarray) -> np.ndarray:
        V_arr = np.asarray(V, dtype=np.float64)
        out = (self.X.T @ (self.X @ V_arr)) / float(self.n_ref)
        if np.any(self.zero_mask):
            out[self.zero_mask, :] = V_arr[self.zero_mask, :]
        return out

    def __matmul__(self, other: np.ndarray) -> np.ndarray:
        arr = np.asarray(other, dtype=np.float64)
        if arr.ndim == 1:
            return self.rmatvec(arr)
        return self.rmatmat(arr)

    def columns(self, idx: np.ndarray | list[int]) -> np.ndarray:
        idx_a = np.asarray(idx, dtype=np.int64)
        cols = (self.X.T @ self.X[:, idx_a]) / float(self.n_ref)
        np.clip(cols, -1.0, 1.0, out=cols)
        cols[idx_a, np.arange(idx_a.size)] = 1.0
        return cols

    def submatrix(self, idx1: np.ndarray | list[int], idx2: np.ndarray | list[int]) -> np.ndarray:
        i1 = np.asarray(idx1, dtype=np.int64)
        i2 = np.asarray(idx2, dtype=np.int64)
        sub = (self.X[:, i1].T @ self.X[:, i2]) / float(self.n_ref)
        np.clip(sub, -1.0, 1.0, out=sub)
        same = i1[:, None] == i2[None, :]
        if np.any(same):
            sub[same] = 1.0
        return sub

    def r_sq_matmat(self, V: np.ndarray) -> np.ndarray:
        """Compute (R * R) @ V without materializing a dense p x p matrix."""
        V_arr = np.asarray(V, dtype=np.float64)
        if V_arr.ndim != 2 or V_arr.shape[0] != self.p:
            raise ValueError(f"Expected V with shape ({self.p}, k), got {V_arr.shape}")
        k = V_arr.shape[1]
        out = np.zeros((self.p, k), dtype=np.float64)
        if k == 0:
            return out
        tile = 512
        inv_n2 = 1.0 / float(self.n_ref * self.n_ref)
        diag_fix = 1.0 - self._col_var * self._col_var
        has_diag_fix = bool(np.any(diag_fix != 0.0))
        for col_i in range(k):
            w = V_arr[:, col_i]
            nz = np.flatnonzero(w != 0.0)
            if nz.size == 0:
                continue
            e2 = out[:, col_i]
            # Exact FLOP comparison: Gram path 2*n^2*(|nz| + p) vs column-tiled path 2*n*p*|nz|.
            if self.n_ref * (int(nz.size) + self.p) < self.p * int(nz.size):
                G = np.zeros((self.n_ref, self.n_ref), dtype=np.float64)
                if nz.size == self.p:
                    for start in range(0, self.p, tile):
                        end = min(start + tile, self.p)
                        Xc = self.X[:, start:end]
                        G += (Xc * w[start:end]) @ Xc.T
                else:
                    for start in range(0, nz.size, tile):
                        sl = nz[start : start + tile]
                        Xc = self.X[:, sl]
                        G += (Xc * w[sl]) @ Xc.T
                G *= inv_n2
                for start in range(0, self.p, tile):
                    end = min(start + tile, self.p)
                    Xc = self.X[:, start:end]
                    gx = G @ Xc
                    gx *= Xc
                    e2[start:end] = np.sum(gx, axis=0)
                if has_diag_fix:
                    if nz.size == self.p:
                        e2 += diag_fix * w
                    else:
                        e2[nz] += diag_fix[nz] * w[nz]
            else:
                for start in range(0, nz.size, tile):
                    sl = nz[start : start + tile]
                    cols = self.columns(sl)
                    np.square(cols, out=cols)
                    e2 += cols @ w[sl]
        return out


def _is_sparse_ld(R: Any) -> bool:
    return bool(sp.issparse(R))


def _dense_p_error(p: int) -> ValueError:
    return ValueError(
        f"Dense p x p LD matrix with p={p} >= {_DENSE_MAX_P} is not supported "
        f"(requires ~{8 * p * p / 1e9:.1f} GB). Pass a FactoredLD(X), scipy.sparse matrix, "
        f"or scipy.sparse.linalg.LinearOperator instead."
    )


@dataclass(frozen=True)
class SpectralLD:
    """Symmetrized LD matrix (or matrix-free operator) and its exact or thin eigendecomposition."""

    R: np.ndarray | None
    U: np.ndarray
    U2: np.ndarray
    lam: np.ndarray
    is_isolated: np.ndarray
    lam_min_raw: float
    m_eff: float
    rank_pos: int
    p: int = 0
    n_null_implicit: int = 0
    lam_tail: float = 0.0
    u2_row_sum: np.ndarray | None = None
    r2_diag: np.ndarray | None = None
    _ld_op: Any = None
    ritz_residual: float = 0.0
    rank_memory_capped: bool = False
    rank_stop_reason: str = ""

    def __post_init__(self) -> None:
        if self.p == 0:
            object.__setattr__(self, "p", int(self.U.shape[0]))

    @property
    def is_thin(self) -> bool:
        return self.n_null_implicit > 0

    @property
    def shape(self) -> tuple[int, int]:
        return (self.p, self.p)

    @property
    def ndim(self) -> int:
        return 2

    def rmatvec(self, v: np.ndarray) -> np.ndarray:
        v_arr = np.asarray(v, dtype=np.float64)
        if self.R is not None:
            return self.R @ v_arr
        op = self._ld_op
        if isinstance(op, FactoredLD):
            return op.rmatvec(v_arr)
        if _is_sparse_ld(op):
            return np.asarray(op @ v_arr, dtype=np.float64).ravel()
        if isinstance(op, LinearOperator):
            return np.asarray(op.matvec(v_arr), dtype=np.float64).ravel()
        raise RuntimeError("SpectralLD has neither dense R nor matrix-free operator")

    def rmatmat(self, V: np.ndarray) -> np.ndarray:
        V_arr = np.asarray(V, dtype=np.float64)
        if self.R is not None:
            return self.R @ V_arr
        op = self._ld_op
        if isinstance(op, FactoredLD):
            return op.rmatmat(V_arr)
        if _is_sparse_ld(op):
            return np.asarray(op @ V_arr, dtype=np.float64)
        if isinstance(op, LinearOperator):
            return np.asarray(op.matmat(V_arr), dtype=np.float64)
        raise RuntimeError("SpectralLD has neither dense R nor matrix-free operator")

    def r_sq_matmat(self, V: np.ndarray) -> np.ndarray:
        """Compute (R * R) @ V without materializing a dense p x p matrix for matrix-free LD."""
        V_arr = np.asarray(V, dtype=np.float64)
        if V_arr.ndim != 2 or V_arr.shape[0] != self.p:
            raise ValueError(f"Expected V with shape ({self.p}, k), got {V_arr.shape}")
        if self.R is not None:
            return (self.R * self.R) @ V_arr
        op = self._ld_op
        if isinstance(op, FactoredLD):
            return op.r_sq_matmat(V_arr)
        if _is_sparse_ld(op):
            if (sp.isspmatrix_csr(op) or isinstance(op, sp.csr_array)) and getattr(op, "has_canonical_format", False):
                op_sq = sp.csr_matrix(
                    (op.data * op.data, op.indices, op.indptr),
                    shape=op.shape,
                    copy=False,
                )
            else:
                op_sq = op.multiply(op)
            return np.asarray(op_sq @ V_arr, dtype=np.float64)
        if isinstance(op, LinearOperator):
            k = V_arr.shape[1]
            out = np.zeros((self.p, k), dtype=np.float64)
            if k == 0:
                return out
            nz_union = np.flatnonzero(np.any(V_arr != 0.0, axis=1))
            if nz_union.size == 0:
                return out
            e = np.zeros(self.p, dtype=np.float64)
            for j in nz_union:
                e[j] = 1.0
                col = np.array(op.matvec(e), dtype=np.float64, copy=True).ravel()
                e[j] = 0.0
                np.clip(col, -1.0, 1.0, out=col)
                col[j] = 1.0
                np.square(col, out=col)
                w_j = V_arr[j, :]
                for col_i in range(k):
                    if w_j[col_i] != 0.0:
                        out[:, col_i] += col * w_j[col_i]
            return out
        raise RuntimeError("SpectralLD has neither dense R nor matrix-free operator")

    def columns(self, idx: np.ndarray | list[int]) -> np.ndarray:
        idx_a = np.asarray(idx, dtype=np.int64)
        if self.R is not None:
            return self.R[:, idx_a]
        op = self._ld_op
        if isinstance(op, FactoredLD):
            return op.columns(idx_a)
        if _is_sparse_ld(op):
            cols = op[:, idx_a].toarray().astype(np.float64, copy=False)
            np.clip(cols, -1.0, 1.0, out=cols)
            cols[idx_a, np.arange(idx_a.size)] = 1.0
            return cols
        if isinstance(op, LinearOperator):
            cols = np.empty((self.p, idx_a.size), dtype=np.float64)
            e = np.zeros(self.p, dtype=np.float64)
            for c_i, j in enumerate(idx_a):
                e[j] = 1.0
                cols[:, c_i] = np.asarray(op.matvec(e), dtype=np.float64).ravel()
                e[j] = 0.0
            np.clip(cols, -1.0, 1.0, out=cols)
            cols[idx_a, np.arange(idx_a.size)] = 1.0
            return cols
        raise RuntimeError("SpectralLD has neither dense R nor matrix-free operator")

    def submatrix(self, idx1: np.ndarray | list[int], idx2: np.ndarray | list[int]) -> np.ndarray:
        i1 = np.asarray(idx1, dtype=np.int64)
        i2 = np.asarray(idx2, dtype=np.int64)
        if self.R is not None:
            return self.R[np.ix_(i1, i2)]
        op = self._ld_op
        if isinstance(op, FactoredLD):
            return op.submatrix(i1, i2)
        if _is_sparse_ld(op):
            sub = op[i1, :][:, i2].toarray().astype(np.float64, copy=False)
            np.clip(sub, -1.0, 1.0, out=sub)
            same = i1[:, None] == i2[None, :]
            if np.any(same):
                sub[same] = 1.0
            return sub
        if isinstance(op, LinearOperator):
            return self.columns(i2)[i1, :]
        raise RuntimeError("SpectralLD has neither dense R nor matrix-free operator")

    def precision_diag(self, inv_d: np.ndarray, inv_d_tail: float = 0.0) -> np.ndarray:
        if not self.is_thin:
            return self.U2 @ inv_d
        rem = 1.0 - self.u2_row_sum
        return self.U2 @ inv_d + rem * inv_d_tail

    def precision_matvec(
        self,
        z_vec: np.ndarray,
        uz: np.ndarray,
        inv_d: np.ndarray,
        inv_d_tail: float = 0.0,
    ) -> np.ndarray:
        if not self.is_thin:
            return self.U @ (uz * inv_d)
        return self.U @ (uz * (inv_d - inv_d_tail)) + inv_d_tail * z_vec

    def a_diag(
        self,
        lam_clean: np.ndarray,
        inv_d: np.ndarray,
        inv_d_tail: float = 0.0,
        lam_tail_eff: float | None = None,
    ) -> np.ndarray:
        lt = self.lam_tail if lam_tail_eff is None else float(lam_tail_eff)
        if not self.is_thin or lt <= 0.0:
            return self.U2 @ ((lam_clean * lam_clean) * inv_d)
        w_top = (lam_clean * lam_clean) * inv_d
        w_tail = self.lam_tail * inv_d_tail
        # Exact continuous extension of the unit-diagonal c0 == 0 formula as lt -> lam_tail.
        base = self.U2 @ (w_top - lam_clean * w_tail) + w_tail
        dl2 = lt * lt - self.lam_tail * self.lam_tail
        if dl2 != 0.0:
            base = base + (dl2 * inv_d_tail) * (1.0 - self.u2_row_sum)
        return np.maximum(base, 0.0)

    def c_matvec(
        self,
        r_vec: np.ndarray | None,
        ur: np.ndarray,
        lam_clean: np.ndarray,
        inv_d: np.ndarray,
        inv_d_tail: float = 0.0,
        lam_tail_eff: float | None = None,
    ) -> np.ndarray:
        lt = self.lam_tail if lam_tail_eff is None else float(lam_tail_eff)
        if not self.is_thin or lt <= 0.0 or r_vec is None:
            return self.U @ ((lam_clean * inv_d) * ur)
        w = lam_clean * inv_d
        w_tail = lt * inv_d_tail
        return self.U @ ((w - w_tail) * ur) + w_tail * r_vec

    def rp_diag(self, lam_clean: np.ndarray, inv_d: np.ndarray, inv_d_tail: float = 0.0) -> np.ndarray:
        if not self.is_thin or self.lam_tail <= 0.0:
            return self.U2 @ (lam_clean * inv_d)
        w = lam_clean * inv_d
        w_tail = self.lam_tail * inv_d_tail
        return self.U2 @ (w - w_tail) + w_tail

    def tail_energy_from_z(self, z_vec: np.ndarray, uz: np.ndarray) -> float:
        if not self.is_thin:
            return 0.0
        r = z_vec - self.U @ uz
        r = r - self.U @ (self.U.T @ r)
        return float(np.dot(r, r))


def validate_z_R(z: np.ndarray, R: Any) -> tuple[np.ndarray, Any]:
    """Validate summary z-scores and LD correlation matrix/operator, raising ValueError on bad input."""
    z_arr = np.asarray(z, dtype=np.float64)
    if z_arr.ndim != 1:
        raise ValueError(f"z must be 1D, got shape {z_arr.shape}")
    p = z_arr.shape[0]
    if p == 0:
        raise ValueError("z must be non-empty")
    if not np.all(np.isfinite(z_arr)):
        raise ValueError("z contains non-finite values")
    if np.any(np.abs(z_arr) > 1e100):
        raise ValueError("z contains values exceeding float64 square-safe limit (1e100)")

    if isinstance(R, SpectralLD):
        if R.p != p:
            raise ValueError(f'SpectralLD p={R.p} != z length {p}')
        return z_arr.copy(), R
    if isinstance(R, FactoredLD):
        if R.p != p:
            raise ValueError(f"FactoredLD must have p={p} columns, got {R.p}")
        return z_arr.copy(), R

    if _is_sparse_ld(R):
        if R.ndim != 2 or R.shape != (p, p):
            raise ValueError(f"Sparse R must have shape ({p}, {p}), got {R.shape}")
        R_csr = R.tocsr().astype(np.float64, copy=False)
        if R_csr.nnz > 0:
            if not np.all(np.isfinite(R_csr.data)):
                raise ValueError("Sparse R contains non-finite values")
            if float(np.max(np.abs(R_csr.data))) > 1.0 + 1e-3:
                raise ValueError("Sparse R entries must lie in [-1, 1] (within 1e-3 tolerance)")
            diff_sp = (R_csr - R_csr.T).tocsr()
            if diff_sp.nnz > 0 and float(np.max(np.abs(diff_sp.data))) > 1e-3:
                raise ValueError("Sparse R must be symmetric (max |R - R^T| > 1e-3)")
        diag = R_csr.diagonal()
        if float(np.max(np.abs(diag - 1.0))) > 1e-3:
            raise ValueError("Sparse R must have unit diagonal (max |diag(R) - 1| > 1e-3)")
        return z_arr.copy(), R_csr

    if isinstance(R, LinearOperator):
        if R.shape != (p, p):
            raise ValueError(f"LinearOperator R must have shape ({p}, {p}), got {R.shape}")
        e0 = np.zeros(p, dtype=np.float64)
        e0[0] = 1.0
        v0 = np.asarray(R.matvec(e0), dtype=np.float64).ravel()
        if v0.shape != (p,) or not np.all(np.isfinite(v0)):
            raise ValueError("LinearOperator R.matvec returned invalid or non-finite output")
        if abs(float(v0[0]) - 1.0) > 1e-3:
            raise ValueError("LinearOperator R must have unit diagonal (|R[0, 0] - 1| > 1e-3)")
        return z_arr.copy(), R

    # Check shape before converting/copying dense R so oversized views fail immediately with zero allocation
    r_shape = getattr(R, "shape", None)
    if r_shape is not None and (len(r_shape) != 2 or tuple(int(s) for s in r_shape) != (p, p)):
        raise ValueError(f"R must have shape ({p}, {p}), got {r_shape}")
    if p >= _DENSE_MAX_P:
        raise _dense_p_error(p)
    R_arr = np.asarray(R, dtype=np.float64)
    if R_arr.ndim != 2 or R_arr.shape != (p, p):
        raise ValueError(f"R must have shape ({p}, {p}), got {R_arr.shape}")
    v_rc = _native.validate_dense_ld(R_arr) if R_arr.flags.c_contiguous else None
    if v_rc is not None:
        if v_rc == 1:
            raise ValueError("R contains non-finite values")
        if v_rc == 2:
            raise ValueError("R must be symmetric (max |R - R^T| > 1e-3)")
        if v_rc == 3:
            raise ValueError("R must have unit diagonal (max |diag(R) - 1| > 1e-3)")
        if v_rc == 4:
            raise ValueError("R entries must lie in [-1, 1] (within 1e-3 tolerance)")
        return z_arr.copy(), R_arr
    if not np.all(np.isfinite(R_arr)):
        raise ValueError("R contains non-finite values")
    if float(np.max(np.abs(R_arr - R_arr.T))) > 1e-3:
        raise ValueError("R must be symmetric (max |R - R^T| > 1e-3)")
    if float(np.max(np.abs(np.diag(R_arr) - 1.0))) > 1e-3:
        raise ValueError("R must have unit diagonal (max |diag(R) - 1| > 1e-3)")
    if float(np.max(np.abs(R_arr))) > 1.0 + 1e-3:
        raise ValueError("R entries must lie in [-1, 1] (within 1e-3 tolerance)")
    return z_arr.copy(), R_arr


def validate_runtime_args(
    device: str | None,
    backend: str | None,
    n_threads: int | None,
) -> tuple[str | None, str, int]:
    """Validate public runtime controls (device, backend, n_threads)."""
    if device is not None and device not in ("auto", "cpu", "cuda"):
        raise ValueError(f"device must be one of None, 'auto', 'cpu', 'cuda'; got {device!r}")
    if backend is not None and backend not in ("auto", "cpp", "numpy"):
        raise ValueError(f"backend must be one of None, 'auto', 'cpp', 'numpy'; got {backend!r}")
    be = "auto" if backend is None else str(backend)
    if be == "cpp":
        from . import _native
        if not _native.native_available():
            raise RuntimeError("backend='cpp' requested, but optional C++20 accelerator is not built")
    if n_threads is None:
        nt = 1
    else:
        if isinstance(n_threads, bool) or not isinstance(n_threads, (int, np.integer)) or int(n_threads) < 1:
            raise ValueError(f"n_threads must be a positive integer or None; got {n_threads!r}")
        nt = int(n_threads)
    return device, be, nt


def validate_optional_n(n: float | None, name: str = "n") -> float | None:
    if n is None:
        return None
    if isinstance(n, bool):
        raise ValueError(f"{name} must be a positive finite number")
    nv = float(n)
    if not np.isfinite(nv) or nv <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {n!r}")
    return nv


def _want_cuda(device: str | None, n_dim: int) -> bool:
    if device == "cpu":
        return False
    if device == "cuda" or (device in (None, "auto") and n_dim >= 1024):
        if device != "cuda" and "torch" not in sys.modules and sys.platform == "linux" and not os.path.exists("/dev/nvidiactl"):
            return False
        try:
            import torch
            return bool(torch.cuda.is_available())
        except Exception:
            return False
    return False


def _check_cuda_vram(p: int, n_dim: int, device: str | None) -> None:
    """Verify CUDA has >= 6 * 8 * n_dim^2 free VRAM for dense eigh, raising ValueError if not."""
    if device == "cuda" and p >= _DENSE_MAX_P:
        raise ValueError(
            f"Dense CUDA eigendecomposition for p={p} >= {_DENSE_MAX_P} is not supported. "
            "Pass a FactoredLD(X), scipy.sparse matrix, or scipy.sparse.linalg.LinearOperator instead."
        )
    try:
        import torch
        if torch.cuda.is_available():
            free_bytes, _ = torch.cuda.mem_get_info()
            req_bytes = 6 * 8 * n_dim * n_dim
            if free_bytes < req_bytes:
                raise ValueError(
                    f"Dense CUDA eigendecomposition for p={p} requires ~{req_bytes / 1e9:.2f} GB VRAM, "
                    f"but only {free_bytes / 1e9:.2f} GB is free. Pass a FactoredLD(X), scipy.sparse matrix, "
                    "or scipy.sparse.linalg.LinearOperator instead."
                )
    except ValueError:
        raise
    except Exception:
        pass


def clear_ld_cache() -> None:
    global _EIGH_CACHE_BYTES
    with _EIGH_CACHE_LOCK:
        _EIGH_CACHE.clear()
        _EIGH_CACHE_BYTES = 0


def _canonicalize_signs(U: np.ndarray, inplace: bool = False) -> np.ndarray:
    """Deterministic sign canonicalization: largest-magnitude entry of each column is positive."""
    k = U.shape[1]
    if k == 0:
        return U
    if U.nbytes < 16_000_000:
        max_idx = np.argmax(np.abs(U), axis=0)
        signs = np.sign(U[max_idx, np.arange(k)])
        signs[signs == 0.0] = 1.0
        if inplace and U.flags.writeable:
            U *= signs[None, :]
            return U
        return U * signs[None, :]
    out = U if (inplace and U.flags.writeable) else U.copy()
    blk = 64
    for c0 in range(0, k, blk):
        c1 = min(k, c0 + blk)
        sub = out[:, c0:c1]
        max_idx = np.argmax(np.abs(sub), axis=0)
        signs = np.sign(sub[max_idx, np.arange(c1 - c0)])
        signs[signs == 0.0] = 1.0
        sub *= signs[None, :]
    return out


def _cache_get(key: tuple[Any, ...]) -> SpectralLD | None:
    with _EIGH_CACHE_LOCK:
        cached = _EIGH_CACHE.get(key)
        if cached is None:
            return None
        _EIGH_CACHE.move_to_end(key)
        return cached[1]


def _cache_put(key: tuple[Any, ...], spec: SpectralLD) -> None:
    global _EIGH_CACHE_BYTES
    nbytes = int(
        (spec.R.nbytes if spec.R is not None else 0)
        + spec.U.nbytes
        + spec.U2.nbytes
        + spec.lam.nbytes
        + spec.is_isolated.nbytes
        + (spec.u2_row_sum.nbytes if spec.u2_row_sum is not None else 0)
        + (spec.r2_diag.nbytes if spec.r2_diag is not None else 0)
    )
    with _EIGH_CACHE_LOCK:
        # Concurrent misses on one LD matrix each store the same key: release the entry being replaced.
        replaced = _EIGH_CACHE.pop(key, None)
        if replaced is not None:
            _EIGH_CACHE_BYTES -= replaced[0]
        while len(_EIGH_CACHE) >= 2 and (_EIGH_CACHE_BYTES + nbytes) > _EIGH_CACHE_MAX_BYTES:
            _, (old_sz, _) = _EIGH_CACHE.popitem(last=False)
            _EIGH_CACHE_BYTES -= old_sz
        _EIGH_CACHE[key] = (nbytes, spec)
        _EIGH_CACHE_BYTES += nbytes


def _single_variant_spectral_ld(
    R_dense: np.ndarray | None = None,
    ld_op: Any = None,
    *,
    thin_arrays: bool = False,
) -> SpectralLD:
    ones_1 = np.ones(1, dtype=np.float64)
    return SpectralLD(
        R=R_dense,
        U=np.ones((1, 1), dtype=np.float64),
        U2=np.ones((1, 1), dtype=np.float64),
        lam=ones_1.copy(),
        is_isolated=np.ones(1, dtype=bool),
        lam_min_raw=1.0,
        m_eff=1.0,
        rank_pos=1,
        p=1,
        n_null_implicit=0,
        lam_tail=0.0,
        u2_row_sum=ones_1.copy() if thin_arrays else None,
        r2_diag=ones_1.copy() if thin_arrays else None,
        _ld_op=ld_op,
    )


def _prepare_factored_ld(R: FactoredLD, device: str | None = None) -> SpectralLD:
    """Exact thin spectral decomposition of R = X^T X / n_ref via tiny n_ref x n_ref Gram eigh."""
    p = R.p
    n_ref = R.n_ref
    want_cuda_key = (device == "cuda") or (device in (None, "auto") and n_ref >= 1024)
    digest = hashlib.blake2b(R.X.ravel().view(np.uint8), digest_size=16).digest()
    key = ("factored", n_ref, p, want_cuda_key, digest)
    cached = _cache_get(key)
    if cached is not None:
        return cached

    if p == 1:
        spec = _single_variant_spectral_ld(ld_op=R, thin_arrays=True)
        _cache_put(key, spec)
        return spec

    def _gram_eigh(X_sub: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        G = (X_sub @ X_sub.T) / float(n_ref)
        G = 0.5 * (G + G.T)
        use_cuda = _want_cuda(device, n_ref)
        if use_cuda:
            import torch
            tG = torch.from_numpy(G).to(device="cuda", dtype=torch.float64)
            tv, tw = torch.linalg.eigh(tG)
            vg, wg = tv.cpu().numpy(), tw.cpu().numpy()
        else:
            vg, wg = eigh(G, check_finite=False)
        lam_max_g = max(1e-12, float(vg[-1])) if vg.size > 0 else 1.0
        tol_g = 1e-12 * max(1.0, lam_max_g)
        pos_g = vg > tol_g
        if not np.any(pos_g):
            return np.zeros(0, dtype=np.float64), np.zeros((X_sub.shape[1], 0), dtype=np.float64)
        lp = vg[pos_g]
        wp = wg[:, pos_g]
        up = (X_sub.T @ wp) / np.sqrt(float(n_ref) * lp)[None, :]
        return lp, up

    iso_mask = R.zero_mask.copy()
    cpl_idx = np.flatnonzero(~iso_mask)
    lam_cpl = np.zeros(0, dtype=np.float64)
    U_cpl_sub = np.zeros((cpl_idx.size, 0), dtype=np.float64)
    u2_cpl_cached: np.ndarray | None = None
    r2_cpl_cached: np.ndarray | None = None
    if cpl_idx.size > 0:
        X_cpl = R.X if not np.any(iso_mask) else R.X[:, cpl_idx]
        lam_cpl, U_cpl_sub = _gram_eigh(X_cpl)
        # Check for any non-zero columns that are orthogonal to all other coupled columns
        if lam_cpl.size > 0:
            u2_cpl_cached = U_cpl_sub * U_cpl_sub
            r2_cpl_cached = u2_cpl_cached @ (lam_cpl * lam_cpl)
            col_v = np.sum(X_cpl * X_cpl, axis=0) / float(n_ref)
            extra_iso = (r2_cpl_cached - col_v * col_v) <= 1e-12
            if np.any(extra_iso):
                u2_cpl_cached = None
                r2_cpl_cached = None
                iso_mask[cpl_idx[extra_iso]] = True
                cpl_idx = np.flatnonzero(~iso_mask)
                if cpl_idx.size > 0:
                    lam_cpl, U_cpl_sub = _gram_eigh(R.X[:, cpl_idx])
                else:
                    lam_cpl = np.zeros(0, dtype=np.float64)
                    U_cpl_sub = np.zeros((0, 0), dtype=np.float64)

    U_cpl_sub = _canonicalize_signs(U_cpl_sub, inplace=True)
    iso_idx = np.flatnonzero(iso_mask)
    n_iso = int(iso_idx.size)
    r_cpl = int(lam_cpl.size)
    k_tot = r_cpl + n_iso

    if n_iso == 0:
        vals = lam_cpl
        vecs = np.ascontiguousarray(U_cpl_sub) if r_cpl > 0 else np.zeros((p, 0), dtype=np.float64)
        is_isolated = np.zeros(k_tot, dtype=bool)
        if vals.size > 1 and not bool(np.all(vals[:-1] <= vals[1:])):
            ord_e = np.argsort(vals, kind="mergesort")
            vals = vals[ord_e]
            vecs = vecs[:, ord_e]
            u2_cpl_cached = None
            r2_cpl_cached = None
        U2 = u2_cpl_cached if (u2_cpl_cached is not None and r_cpl > 0) else (vecs * vecs)
    else:
        vals = np.empty(k_tot, dtype=np.float64)
        vecs = np.zeros((p, k_tot), dtype=np.float64)
        is_isolated = np.zeros(k_tot, dtype=bool)
        if r_cpl > 0:
            vals[:r_cpl] = lam_cpl
            vecs[cpl_idx, :r_cpl] = U_cpl_sub
        vals[r_cpl:] = 1.0
        vecs[iso_idx, np.arange(r_cpl, k_tot)] = 1.0
        is_isolated[r_cpl:] = True
        ord_e = np.argsort(vals, kind="mergesort")
        vals = vals[ord_e]
        vecs = vecs[:, ord_e]
        is_isolated = is_isolated[ord_e]
        U2 = vecs * vecs
        r2_cpl_cached = None

    n_null_imp = int(p - k_tot)
    lam_min_raw = 0.0 if n_null_imp > 0 else (float(vals[0]) if vals.size > 0 else 0.0)
    lam = np.maximum(vals, 0.0)
    tol_pos = 1e-10 * max(1.0, float(lam[-1]) if lam.size > 0 else 1.0)
    rank_pos = int(np.sum(lam > tol_pos))
    lam_sum = float(np.sum(lam))
    if lam_sum > 0.0:
        m_eff = float((np.sum(np.sqrt(lam))) ** 2 / lam_sum)
    else:
        m_eff = float(p)
    m_eff = float(np.clip(m_eff, 1.0, float(p)))

    u2_row_sum = np.clip(np.sum(U2, axis=1), 0.0, 1.0)
    r2_diag = r2_cpl_cached if (r2_cpl_cached is not None and n_iso == 0 and np.all(vals >= 0.0)) else (U2 @ (lam * lam))

    spec = SpectralLD(
        R=None,
        U=vecs,
        U2=U2,
        lam=lam,
        is_isolated=is_isolated,
        lam_min_raw=lam_min_raw,
        m_eff=m_eff,
        rank_pos=max(1, rank_pos),
        p=p,
        n_null_implicit=n_null_imp,
        lam_tail=0.0,
        u2_row_sum=u2_row_sum,
        r2_diag=r2_diag,
        _ld_op=R,
    )
    _cache_put(key, spec)
    return spec


def _orth_against_blocks(V: np.ndarray, Q_list: list[np.ndarray], tol_drop: float = 1e-8) -> np.ndarray:
    """Two-pass classical Gram-Schmidt against Q_list, followed by Gram-eigh rank filtering."""
    n_rows = V.shape[0]
    used = sum(Q.shape[1] for Q in Q_list)
    rem = n_rows - used
    if V.shape[1] == 0 or rem <= 0:
        return np.zeros((n_rows, 0), dtype=np.float64)
    W = V.copy()
    for _ in range(2):
        for Q in Q_list:
            if Q.shape[1] > 0:
                W -= Q @ (Q.T @ W)
    # Gram-eigh operates on squared singular values; floor threshold at 1e-12 * gmax above float64 eps.
    G = W.T @ W
    G = 0.5 * (G + G.T)
    gv, gu = eigh(G, check_finite=False)
    gmax = float(gv[-1]) if gv.size > 0 else 0.0
    if gmax <= 1e-14:
        return np.zeros((n_rows, 0), dtype=np.float64)
    thresh = max(1e-14, (tol_drop * tol_drop) * gmax, 1e-12 * gmax)
    idx = np.flatnonzero(gv > thresh)
    if idx.size == 0:
        return np.zeros((n_rows, 0), dtype=np.float64)
    if idx.size > rem:
        idx = idx[-rem:]
    Q_new = (W @ gu[:, idx]) / np.sqrt(gv[idx])[None, :]
    for _ in range(2):
        for Q in Q_list:
            if Q.shape[1] > 0:
                Q_new -= Q @ (Q.T @ Q_new)
    norms = np.linalg.norm(Q_new, axis=0)
    ok = norms > 0.5
    if not np.any(ok):
        return np.zeros((n_rows, 0), dtype=np.float64)
    Q_new = Q_new[:, ok] / norms[ok][None, :]
    Q_new, r_mat = np.linalg.qr(Q_new, mode="reduced")
    r_ok = np.abs(np.diag(r_mat)) > 0.5
    return Q_new[:, r_ok]

def _trim_exact_top(
    ev_all: np.ndarray,
    U_all: np.ndarray,
    k_take: int,
    n_dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice top-k_take eigenpairs from an ascending full/partial eigensystem, trimming split tie groups."""
    if k_take <= 0 or ev_all.size == 0:
        return np.zeros(0, dtype=np.float64), np.zeros((U_all.shape[0], 0), dtype=np.float64)
    ev_k = ev_all[-k_take:]
    U_k = U_all[:, -k_take:]
    scale = max(1.0, float(np.max(np.abs(ev_k))))
    if ev_all.size > k_take and k_take < n_dim:
        cut_val = float(ev_all[-(k_take + 1)])
        if abs(float(ev_k[0]) - cut_val) <= 1e-6 * scale:
            keep = ev_k > cut_val + 1e-6 * scale
            return ev_k[keep], U_k[:, keep]
    return ev_k, U_k


def _lanczos_bounds(op: Any, n_dim: int, steps: int = 24) -> tuple[float, float]:
    """Deterministic Lanczos extremal eigenvalue estimate (DCT-IV start, zero RNG)."""
    mv = (
        (lambda v: np.asarray(op.matvec(v), dtype=np.float64).ravel())
        if isinstance(op, LinearOperator)
        else (lambda v: np.asarray(op @ v, dtype=np.float64).ravel())
    )
    m = min(n_dim, steps)
    v = np.cos((np.pi / float(n_dim)) * (np.arange(n_dim, dtype=np.float64) + 0.5) * 0.5)
    vn = float(np.linalg.norm(v))
    v = v / max(vn, 1e-30)
    alphas = np.empty(m, dtype=np.float64)
    betas = np.empty(max(0, m - 1), dtype=np.float64)
    v_prev = np.zeros(n_dim, dtype=np.float64)
    beta = 0.0
    k_eff = 0
    for j in range(m):
        w = mv(v) - (beta * v_prev if j > 0 else 0.0)
        a = float(np.dot(v, w))
        alphas[j] = a
        w = w - a * v
        k_eff = j + 1
        if j < m - 1:
            b = float(np.linalg.norm(w))
            if b <= 1e-12:
                break
            betas[j] = b
            v_prev = v
            v = w / b
            beta = b
    T = np.diag(alphas[:k_eff])
    if k_eff > 1:
        bs = betas[: k_eff - 1]
        T += np.diag(bs, 1) + np.diag(bs, -1)
    ev_t = np.linalg.eigvalsh(T)
    return float(ev_t[0]), float(ev_t[-1])


def _orthonormalize_block(M: np.ndarray, tol_drop: float = 1e-8) -> np.ndarray:
    """Fast Cholesky-QR with exact Gram-eigh + QR rank-filtering fallback."""
    n_rows, nc = M.shape
    if nc == 0:
        return np.zeros((n_rows, 0), dtype=np.float64)
    Mc = np.ascontiguousarray(M, dtype=np.float64)
    G = blas.dsyrk(1.0, Mc.T, lower=0, trans=0)
    diag_g = np.diag(G)
    gmax_d = float(np.max(diag_g)) if diag_g.size > 0 else 0.0
    if gmax_d <= 1e-14:
        return np.zeros((n_rows, 0), dtype=np.float64)
    if float(np.min(diag_g)) > 1e-10 * gmax_d:
        try:
            U_ch = cholesky(G, lower=False, check_finite=False)
            d_u = np.diag(U_ch)
            if float(np.min(d_u)) > 1e-5 * float(np.max(d_u)):
                return np.ascontiguousarray(
                    solve_triangular(U_ch, Mc.T, lower=False, trans="T", check_finite=False).T
                )
        except np.linalg.LinAlgError:
            pass
    return _orth_against_blocks(Mc, [], tol_drop=tol_drop)


def _subspace_eigh(
    op: Any,
    n_dim: int,
    k: int,
    oversample: int = 64,
    max_iter: int = 200,
    tol: float = 1e-8,
    Q_warm: np.ndarray | None = None,
    Y_warm: np.ndarray | None = None,
    return_basis: bool = False,
    n_threads: int = 1,
) -> tuple[Any, ...]:
    """Deterministic Chebyshev-Filtered Subspace Iteration (DCT-IV start, zero RNG).

    Handles repeated eigenvalues cleanly via exact residual-Rayleigh spectral cutoff and
    rank-filtered orthonormalization, and trims any exact eigenvalue tie group straddling
    the rank-``k`` truncation boundary so the returned span is a unique invariant subspace
    (order-, allele-flip-, and thread-invariant).
    """
    l_dim = min(n_dim, k + oversample)
    is_csr = bool(sp.isspmatrix_csr(op))
    use_cpp_csr = bool(is_csr and _native.native_available())
    if use_cpp_csr:
        csr_data = np.ascontiguousarray(op.data, dtype=np.float64)
        csr_idx = np.ascontiguousarray(op.indices, dtype=np.int32)
        csr_ptr = np.ascontiguousarray(op.indptr, dtype=np.int32)
    else:
        csr_data = csr_idx = csr_ptr = None

    def mm(M: np.ndarray) -> np.ndarray:
        if use_cpp_csr and M.shape[1] > 0:
            Mc = np.ascontiguousarray(M, dtype=np.float64)
            out = np.empty_like(Mc)
            if _native.csr_cheb_step(csr_data, csr_idx, csr_ptr, Mc, None, 1.0, 0.0, 0.0, out, n_threads):
                return out
        return (
            np.asarray(op.matmat(M), dtype=np.float64)
            if isinstance(op, LinearOperator)
            else np.asarray(op @ M, dtype=np.float64)
        )

    def mv(v: np.ndarray) -> np.ndarray:
        return (
            np.asarray(op.matvec(v), dtype=np.float64).ravel()
            if isinstance(op, LinearOperator)
            else np.asarray(op @ v, dtype=np.float64).ravel()
        )

    if Q_warm is not None and Q_warm.shape[1] > 0 and l_dim < n_dim:
        m_w = min(Q_warm.shape[1], l_dim)
        Q_w = Q_warm[:, -m_w:]
        need = l_dim - m_w
        if need > 0:
            ii = (np.arange(n_dim, dtype=np.float64) + 0.5)[:, None]
            jj = (np.arange(m_w, m_w + need + 16, dtype=np.float64) + 0.5)[None, :]
            Q_add = np.cos((np.pi / float(n_dim)) * (ii * jj))
            Q_add = _orth_against_blocks(Q_add, [Q_w])
            if Q_add.shape[1] > need:
                Q_add = Q_add[:, :need]
            Q0 = np.ascontiguousarray(np.hstack((Q_w, Q_add)))
            Y_add = mm(Q_add)
            Y0 = np.ascontiguousarray(np.hstack((Y_warm[:, -m_w:], Y_add))) if Y_warm is not None else mm(Q0)
        else:
            Q0 = np.ascontiguousarray(Q_w)
            Y0 = np.ascontiguousarray(Y_warm[:, -m_w:]) if Y_warm is not None else mm(Q0)
    else:
        ii = (np.arange(n_dim, dtype=np.float64) + 0.5)[:, None]
        jj = (np.arange(l_dim, dtype=np.float64) + 0.5)[None, :]
        Q0 = np.cos((np.pi / float(n_dim)) * (ii * jj))
        Q0, _ = np.linalg.qr(Q0, mode="reduced")
        Q0 = np.ascontiguousarray(Q0)
        Y0 = mm(Q0)
    k_take = min(k, Q0.shape[1])
    if k_take == 0:
        z_ev = np.zeros(0, dtype=np.float64)
        z_u = np.zeros((n_dim, 0), dtype=np.float64)
        return (z_ev, z_u, 0.0, Q0, Y0) if return_basis else (z_ev, z_u, 0.0)

    B0 = Q0.T @ Y0
    B0 = 0.5 * (B0 + B0.T)
    ev, ec = eigh(B0, check_finite=False)
    Q0 = np.ascontiguousarray(Q0 @ ec)
    Y0 = np.ascontiguousarray(Y0 @ ec)
    if Q0.shape[1] == n_dim:
        ev_k = ev[-k_take:]
        U_k = Q0[:, -k_take:]
        RU_k = Y0[:, -k_take:]
        scale = max(1.0, float(np.max(np.abs(ev_k))))
        diff_k = RU_k - U_k * ev_k[None, :]
        res = float(np.sqrt(np.max(np.einsum("ij,ij->j", diff_k, diff_k)))) / scale
        return (ev_k, U_k, res, Q0, Y0) if return_basis else (ev_k, U_k, res)

    def _trim_ties(ev_all: np.ndarray, Q_all: np.ndarray, Y_all: np.ndarray) -> tuple[Any, ...]:
        ev_k = ev_all[-k_take:]
        U_k = Q_all[:, -k_take:]
        RU_k = Y_all[:, -k_take:]
        scale = max(1.0, float(np.max(np.abs(ev_k))))
        if l_dim > k_take and k_take < n_dim:
            cut_val = float(ev_all[-(k_take + 1)])
            if abs(float(ev_k[0]) - cut_val) <= 1e-6 * scale:
                keep = ev_k > cut_val + 1e-6 * scale
                ev_k = ev_k[keep]
                U_k = U_k[:, keep]
                RU_k = RU_k[:, keep]
        if ev_k.size == 0:
            return (ev_k, U_k, 0.0, Q_all, Y_all) if return_basis else (ev_k, U_k, 0.0)
        scale_out = max(1.0, float(np.max(np.abs(ev_k))))
        diff_out = RU_k - U_k * ev_k[None, :]
        res_out = float(np.sqrt(np.max(np.einsum("ij,ij->j", diff_out, diff_out)))) / scale_out
        return (ev_k, U_k, res_out, Q_all, Y_all) if return_basis else (ev_k, U_k, res_out)

    # Zero-oversample edge case (e.g. k_req == n_dim - 1): expand via exact Block-Krylov
    if l_dim <= k_take:
        for it in range(1, max_iter + 1):
            ev_k = ev[-k_take:]
            U_k = Q0[:, -k_take:]
            RU_k = Y0[:, -k_take:]
            scale = max(1.0, float(np.max(np.abs(ev_k))))
            diff_k = RU_k - U_k * ev_k[None, :]
            res = float(np.sqrt(np.max(np.einsum("ij,ij->j", diff_k, diff_k)))) / scale
            if res <= tol or it == max_iter:
                return _trim_ties(ev, Q0, Y0)
            R1 = Y0 - Q0 * ev[None, :]
            Q1 = _orth_against_blocks(R1, [Q0])
            if Q1.shape[1] == 0:
                return _trim_ties(ev, Q0, Y0)
            Y1 = mm(Q1)
            W = np.hstack((Q0, Q1))
            YW = np.hstack((Y0, Y1))
            B = W.T @ YW
            B = 0.5 * (B + B.T)
            ev_w, ec_w = eigh(B, check_finite=False)
            ev = ev_w[-l_dim:]
            ec_l = ec_w[:, -l_dim:]
            Q0 = np.ascontiguousarray(W @ ec_l)
            Y0 = np.ascontiguousarray(YW @ ec_l)
        return _trim_ties(ev, Q0, Y0)

    a_low, lam_hi = _lanczos_bounds(op, n_dim, steps=24)
    a_low = min(a_low - 0.02 * max(1e-6, lam_hi - a_low), float(ev[0]) - 1e-3)
    # Derived conditioning cap: keep T_deg(x_max) <= eps^(-1/4) (~1e4) so wanted block never loses rank
    cheb_log_cap = -0.25 * math.log(float(np.finfo(np.float64).eps))
    deg_cap = 48

    buf_b1: np.ndarray | None = None
    buf_b2: np.ndarray | None = None
    buf_y: np.ndarray | None = None

    for it in range(1, max_iter + 1):
        ev_k = ev[-k_take:]
        U_k = Q0[:, -k_take:]
        RU_k = Y0[:, -k_take:]
        scale = max(1.0, float(np.max(np.abs(ev_k))))
        diff_k = RU_k - U_k * ev_k[None, :]
        res_cols = np.sqrt(np.einsum("ij,ij->j", diff_k, diff_k)) / scale
        res = float(np.max(res_cols))
        if res <= tol or it == max_iter:
            return _trim_ties(ev, Q0, Y0)

        lam_hi = max(lam_hi, float(ev[-1]))
        b_cut = float(ev[0])
        # Degenerate top plateau (multiplicity >= l_dim): infer unwanted upper edge from worst residual
        if (float(ev[-k_take]) - b_cut) <= 1e-4 * max(1e-6, lam_hi - a_low):
            j_w = int(np.argmax(res_cols))
            rw = diff_k[:, j_w]
            rn = float(np.linalg.norm(rw))
            if rn > 1e-14:
                rw_u = rw / rn
                rq = float(np.dot(rw_u, mv(rw_u)))
                if rq < float(ev[-k_take]) - 1e-6 * scale:
                    b_cut = 0.5 * (rq + float(ev[-k_take]))
                    if rq < a_low:
                        a_low = rq - 0.05 * max(1e-6, lam_hi - rq)

        e_h = 0.5 * (b_cut - a_low)
        c_h = 0.5 * (b_cut + a_low)
        m_cur = Q0.shape[1]
        if e_h > 1e-12 and lam_hi > b_cut + 1e-12:
            x_max = (lam_hi - c_h) / e_h
            ach = math.acosh(max(1.0, x_max))
            deg = max(2, min(deg_cap, int(math.floor(cheb_log_cap / max(ach, 1e-12)))))
            sigma = e_h / max(lam_hi - c_h, e_h * 1.0001)
            sigma1 = sigma
            if buf_b1 is None or buf_b1.shape != (n_dim, m_cur):
                buf_b1 = np.empty((n_dim, m_cur), dtype=np.float64)
                buf_b2 = np.empty((n_dim, m_cur), dtype=np.float64)
                buf_y = np.empty((n_dim, m_cur), dtype=np.float64)
            assert buf_b2 is not None and buf_y is not None
            np.multiply(Q0, c_h, out=buf_b1)
            np.subtract(Y0, buf_b1, out=buf_b1)
            buf_b1 *= (sigma1 / e_h)
            t_prev, t_cur, t_next = Q0, buf_b1, buf_b2
            for _ in range(2, deg + 1):
                sigma_new = 1.0 / (2.0 / sigma1 - sigma)
                a_s = 2.0 * sigma_new / e_h
                b_s = -a_s * c_h
                g_s = -(sigma * sigma_new)
                if use_cpp_csr and _native.csr_cheb_step(
                    csr_data, csr_idx, csr_ptr, t_cur, t_prev, a_s, b_s, g_s, t_next, n_threads
                ):
                    pass
                else:
                    rv = mm(t_cur)
                    rv *= a_s
                    rv += b_s * t_cur
                    rv += g_s * t_prev
                    np.copyto(t_next, rv)
                t_prev, t_cur, t_next = t_cur, t_next, (buf_y if t_prev is Q0 else t_prev)
                sigma = sigma_new
            Q_new = _orthonormalize_block(t_cur)
            if Q_new.shape[1] == m_cur:
                Q0 = Q_new
            else:
                Q_ext = _orth_against_blocks(Q_new, [Q0])
                if Q_ext.shape[1] > 0:
                    Q0 = np.ascontiguousarray(np.hstack((Q0, Q_ext)))
                else:
                    R1 = Y0 - Q0 * ev[None, :]
                    Q1 = _orth_against_blocks(R1, [Q0])
                    if Q1.shape[1] == 0:
                        return _trim_ties(ev, Q0, Y0)
                    Q0 = np.ascontiguousarray(np.hstack((Q0, Q1)))
        else:
            R1 = Y0 - Q0 * ev[None, :]
            Q1 = _orth_against_blocks(R1, [Q0])
            if Q1.shape[1] == 0:
                return _trim_ties(ev, Q0, Y0)
            Q0 = np.ascontiguousarray(np.hstack((Q0, Q1)))

        if use_cpp_csr and buf_y is not None and buf_y.shape == Q0.shape and _native.csr_cheb_step(
            csr_data, csr_idx, csr_ptr, Q0, None, 1.0, 0.0, 0.0, buf_y, n_threads
        ):
            Y0 = buf_y
        else:
            Y0 = mm(Q0)
        B = Q0.T @ Y0
        B = 0.5 * (B + B.T)
        ev_w, ec_w = eigh(B, check_finite=False)
        if float(ev_w[0]) < a_low:
            a_low = float(ev_w[0]) - 0.02 * max(1e-6, float(ev_w[-1] - ev_w[0]))
        if ev_w.size > l_dim:
            ev = ev_w[-l_dim:]
            ec = ec_w[:, -l_dim:]
        else:
            ev = ev_w
            ec = ec_w
        Q0 = np.ascontiguousarray(Q0 @ ec)
        Y0 = np.ascontiguousarray(Y0 @ ec)

    return _trim_ties(ev, Q0, Y0)


def _prepare_operator_ld(
    R: Any,
    max_rank: int | None = None,
    n_threads: int = 1,
) -> SpectralLD:
    """Truncated leading rank-k spectral approximation for scipy.sparse or LinearOperator LD matrices."""
    is_sp = _is_sparse_ld(R)
    p = int(R.shape[0])

    if is_sp:
        R_csr = R.tocsr().astype(np.float64, copy=False)
        R_sym = (0.5 * (R_csr + R_csr.T)).tocsr()
        diag_cur = R_sym.diagonal()
        if float(np.max(np.abs(diag_cur - 1.0))) > 0.0:
            R_sym = (R_sym + sp.diags(1.0 - diag_cur, format="csr")).tocsr()
        if R_sym.nnz > 0:
            R_sym.data = np.clip(R_sym.data, -1.0, 1.0)
        h = hashlib.blake2b(digest_size=16)
        h.update(R_sym.data.view(np.uint8))
        h.update(R_sym.indices.view(np.uint8))
        h.update(R_sym.indptr.view(np.uint8))
        key = ("sparse", p, int(R_sym.nnz), max_rank, h.digest())
        cached = _cache_get(key)
        if cached is not None:
            return cached
        op_use: Any = R_sym
        R_abs = R_sym.copy()
        R_abs.data = np.abs(R_abs.data)
        off_abs = np.asarray(R_abs.sum(axis=1)).ravel() - 1.0
        iso_mask = off_abs <= 1e-12
        r2_diag_exact: np.ndarray | None = np.asarray(R_sym.multiply(R_sym).sum(axis=1)).ravel()
    else:
        if p > 1:
            idx_p = np.arange(p, dtype=np.float64) + 0.5
            for a_k, b_k in ((1.0, 2.0), (1.0, 3.0), (2.0, 5.0)):
                u_p = np.cos((np.pi * a_k / float(p)) * idx_p)
                v_p = np.cos((np.pi * b_k / float(p)) * idx_p)
                rv = np.asarray(R.matvec(v_p), dtype=np.float64).ravel()
                ru = np.asarray(R.matvec(u_p), dtype=np.float64).ravel()
                denom = max(1.0, float(np.linalg.norm(u_p) * np.linalg.norm(rv)), float(np.linalg.norm(v_p) * np.linalg.norm(ru)))
                if abs(float(np.dot(u_p, rv) - np.dot(v_p, ru))) > 1e-6 * denom:
                    raise ValueError("LinearOperator LD must be symmetric (|u^T R v - v^T R u| > 1e-6)")
        key = None
        op_use = R
        iso_mask = np.zeros(p, dtype=bool)
        r2_diag_exact = None

    if p == 1:
        spec = _single_variant_spectral_ld(ld_op=op_use, thin_arrays=True)
        if key is not None:
            _cache_put(key, spec)
        return spec

    iso_idx = np.flatnonzero(iso_mask)
    cpl_idx = np.flatnonzero(~iso_mask)
    n_iso = int(iso_idx.size)
    n_cpl = int(cpl_idx.size)

    if max_rank is not None and max_rank < 1:
        raise ValueError(f"max_rank must be >= 1, got {max_rank}")

    lam_cpl = np.zeros(0, dtype=np.float64)
    U_cpl_sub = np.zeros((n_cpl, 0), dtype=np.float64)
    ritz_res = 0.0
    rank_mem_capped = False
    rank_stop_reason = "full_rank"
    if n_cpl > 0:
        if is_sp and n_iso > 0:
            op_sub: Any = op_use[cpl_idx, :][:, cpl_idx].tocsr()
        else:
            op_sub = op_use

        if max_rank is not None:
            rank_stop_reason = "explicit_max_rank"
            k_req = min(n_cpl, int(max_rank))
            if k_req >= n_cpl - 1:
                if is_sp and n_cpl < _DENSE_MAX_P:
                    vs, us = eigh(op_sub.toarray(), check_finite=False)
                    lam_cpl, U_cpl_sub = _trim_exact_top(vs, us, k_req, n_cpl)
                    ritz_res = 0.0
                else:
                    lam_cpl, U_cpl_sub, ritz_res = _subspace_eigh(op_sub, n_cpl, k_req, oversample=0, n_threads=n_threads)
            else:
                lam_cpl, U_cpl_sub, ritz_res = _subspace_eigh(op_sub, n_cpl, k_req, n_threads=n_threads)
        else:
            # Adaptive data-driven rank selection capped by measured available RAM
            # Block-Krylov holds ~8 n_cpl-vectors per column (W[3]+YW[3]+Q0+Y0 = 64*n_cpl bytes).
            avail_bytes = _available_memory_bytes()
            mem_budget = _SPARSE_MEM_SHARE * float(avail_bytes)
            k_mem = max(64, int(mem_budget // max(1, 64 * n_cpl)))
            k_cap = min(n_cpl, k_mem)
            krylov_tol = 1e-8

            def _eval_stop(ev_cur: np.ndarray, k_cur: int, ritz_cur: float) -> tuple[bool, bool, str]:
                r_kept_c = int(ev_cur.size)
                if r_kept_c >= n_cpl:
                    return True, False, "full_rank"
                if r_kept_c > 0:
                    lam_pos_c = np.maximum(ev_cur, 0.0)
                    lam_min_c = float(lam_pos_c[0])
                    n_rem_c = n_cpl - r_kept_c
                    tr_rem_c = max(0.0, float(n_cpl) - float(np.sum(lam_pos_c)))
                    if lam_min_c <= 1e-4 or tr_rem_c <= 1e-10 * float(n_cpl):
                        return True, False, "exact_rank"
                    lam_tail_c = tr_rem_c / float(n_rem_c)
                    if lam_min_c <= 1.05 * max(lam_tail_c, 1e-12):
                        return True, False, "flat_tail"
                if (
                    r_kept_c >= 64
                    and float(lam_pos_c[-1] - lam_min_c) > 1e-6 * max(1.0, float(lam_pos_c[-1]))
                    and float(lam_pos_c[r_kept_c // 2]) <= 1.05 * max(lam_min_c, 1e-12)
                ):
                    return True, False, "flat_spectrum"
                if k_cur >= k_cap:
                    if k_cap < n_cpl:
                        return True, True, "memory_cap"
                    return True, False, "full_rank"
                return False, False, ""

            k_cur = min(k_cap, 64)
            if is_sp and n_cpl < _DENSE_MAX_P and (8 * n_cpl * n_cpl <= _SPARSE_DENSE_EIGH_MAX_BYTES):
                lam_cpl, U_cpl_sub = eigh(op_sub.toarray(), check_finite=False)
                ritz_res = 0.0
                rank_mem_capped = False
                rank_stop_reason = "full_rank"
            else:
                Q_w: np.ndarray | None = None
                Y_w: np.ndarray | None = None
                while True:
                    if is_sp and n_cpl < _DENSE_MAX_P and (6 * (k_cur + 64) >= n_cpl) and (32 * n_cpl * n_cpl <= mem_budget):
                        lam_cpl, U_cpl_sub = eigh(op_sub.toarray(), check_finite=False)
                        ritz_res = 0.0
                        rank_mem_capped = False
                        rank_stop_reason = "full_rank"
                        break
                    if k_cur >= n_cpl - 1:
                        lam_cpl, U_cpl_sub, ritz_res = _subspace_eigh(op_sub, n_cpl, k_cur, oversample=0, n_threads=n_threads)
                        rank_mem_capped = False
                        rank_stop_reason = "full_rank"
                        break
                    lam_cpl, U_cpl_sub, ritz_res, Q_w, Y_w = _subspace_eigh(
                        op_sub, n_cpl, k_cur, tol=krylov_tol, Q_warm=Q_w, Y_warm=Y_w, return_basis=True, n_threads=n_threads,
                    )
                    stop_now, mem_cap, stop_why = _eval_stop(lam_cpl, k_cur, ritz_res)
                    if stop_now:
                        rank_mem_capped = mem_cap
                        rank_stop_reason = stop_why
                        break
                    k_cur = min(k_cap, k_cur * 2)

    U_cpl_sub = _canonicalize_signs(U_cpl_sub)
    r_cpl = int(lam_cpl.size)
    k_tot = r_cpl + n_iso

    vals = np.empty(k_tot, dtype=np.float64)
    vecs = np.zeros((p, k_tot), dtype=np.float64)
    is_isolated = np.zeros(k_tot, dtype=bool)
    if r_cpl > 0:
        vals[:r_cpl] = lam_cpl
        if n_iso == 0:
            vecs[:, :r_cpl] = U_cpl_sub
        else:
            vecs[cpl_idx, :r_cpl] = U_cpl_sub
    if n_iso > 0:
        vals[r_cpl:] = 1.0
        vecs[iso_idx, np.arange(r_cpl, k_tot)] = 1.0
        is_isolated[r_cpl:] = True

    ord_e = np.argsort(vals, kind="mergesort")
    vals = vals[ord_e]
    vecs = vecs[:, ord_e]
    is_isolated = is_isolated[ord_e]

    n_null_imp = int(p - k_tot)
    lam = np.maximum(vals, 0.0)
    trace_rem = max(0.0, float(p) - float(np.sum(lam)))
    if n_null_imp > 0 and trace_rem > 1e-10 * float(p):
        lam_tail = trace_rem / float(n_null_imp)
    else:
        lam_tail = 0.0

    lam_min_raw = (
        min(lam_tail, float(vals[0])) if (n_null_imp > 0 and vals.size > 0)
        else (lam_tail if n_null_imp > 0 else float(vals[0]))
    )
    tol_pos = 1e-10 * max(1.0, float(lam[-1]) if lam.size > 0 else 1.0)
    rank_pos = int(np.sum(lam > tol_pos)) + (n_null_imp if lam_tail > tol_pos else 0)

    # Exact trace-preserving Galwey m_eff = (sum sqrt(lam))^2 / sum(lam)
    sqrt_sum = float(np.sum(np.sqrt(lam))) + (float(n_null_imp) * math.sqrt(lam_tail) if lam_tail > 0.0 else 0.0)
    lam_sum = float(np.sum(lam)) + (float(n_null_imp) * lam_tail if lam_tail > 0.0 else 0.0)
    if lam_sum > 0.0:
        m_eff = float((sqrt_sum * sqrt_sum) / lam_sum)
    else:
        m_eff = float(p)
    m_eff = float(np.clip(m_eff, 1.0, float(p)))

    U2 = vecs * vecs
    u2_row_sum = np.clip(np.sum(U2, axis=1), 0.0, 1.0)
    if r2_diag_exact is not None:
        r2_diag = r2_diag_exact
    else:
        r2_diag = U2 @ (lam * lam) + (lam_tail * lam_tail) * (1.0 - u2_row_sum)

    spec = SpectralLD(
        R=None,
        U=vecs,
        U2=U2,
        lam=lam,
        is_isolated=is_isolated,
        lam_min_raw=lam_min_raw,
        m_eff=m_eff,
        rank_pos=max(1, rank_pos),
        p=p,
        n_null_implicit=n_null_imp,
        lam_tail=lam_tail,
        u2_row_sum=u2_row_sum,
        r2_diag=r2_diag,
        ritz_residual=ritz_res,
        rank_memory_capped=rank_mem_capped,
        rank_stop_reason=rank_stop_reason,
        _ld_op=op_use,
    )
    if key is not None:
        _cache_put(key, spec)
    return spec


def prepare_spectral_ld(
    R: Any,
    device: str | None = None,
    max_rank: int | None = None,
    n_threads: int | None = None,
) -> SpectralLD:
    """Return cached exact (dense/FactoredLD) or truncated rank-k (sparse/LinearOperator) eigendecomposition.

    Unlike dense arrays and ``FactoredLD(X)`` (which compute the exact positive spectrum),
    ``scipy.sparse`` and ``LinearOperator`` inputs adaptively grow the leading rank
    (up to ``max_rank`` if given, or 25% of measured available RAM) until the
    remaining spectrum is negligible or flat, pooling the remaining ``p - k`` eigenvalues into a single
    trace-preserving mean ``lam_tail``. Pass a precomputed ``SpectralLD`` with a larger
    ``max_rank`` directly to ``finemap()`` or ``coloc()`` when higher rank is needed.
    """
    if isinstance(R, SpectralLD):
        return R
    if isinstance(R, FactoredLD):
        return _prepare_factored_ld(R, device=device)
    if _is_sparse_ld(R) or isinstance(R, LinearOperator):
        return _prepare_operator_ld(R, max_rank=max_rank, n_threads=max(1, int(n_threads or 1)))

    r_shape = getattr(R, "shape", None)
    if r_shape is not None and len(r_shape) >= 1 and int(r_shape[0]) >= _DENSE_MAX_P:
        raise _dense_p_error(int(r_shape[0]))
    R_c = np.ascontiguousarray(R, dtype=np.float64)
    p = R_c.shape[0]
    if p >= _DENSE_MAX_P:
        raise _dense_p_error(p)
    if device == "cuda":
        _check_cuda_vram(p, p, device)

    want_cuda_key = (device == "cuda") or (device in (None, "auto") and p >= 1024)
    digest = hashlib.blake2b(R_c.ravel().view(np.uint8), digest_size=16).digest()
    key = (p, want_cuda_key, digest)
    cached = _cache_get(key)
    if cached is not None:
        return cached

    R_sym = 0.5 * (R_c + R_c.T)
    np.fill_diagonal(R_sym, 1.0)
    np.clip(R_sym, -1.0, 1.0, out=R_sym)

    if p == 1:
        spec = _single_variant_spectral_ld(R_dense=R_sym)
    else:
        # Peel off isolated/uncorrelated variants (exact canonical basis vectors e_j, lam = 1)
        # so eigh never mixes them into an arbitrary rotation and pooling leaves them intact.
        off_abs = np.sum(np.abs(R_sym), axis=1) - 1.0
        iso_mask = off_abs <= 1e-12
        iso_idx = np.flatnonzero(iso_mask)
        cpl_idx = np.flatnonzero(~iso_mask)
        n_iso = int(iso_idx.size)
        n_cpl = int(cpl_idx.size)
        if n_iso == 0:
            use_cuda = _want_cuda(device, n_cpl)
            if use_cuda:
                _check_cuda_vram(p, n_cpl, device)
                import torch
                tR = torch.from_numpy(R_sym).to(device="cuda", dtype=torch.float64)
                tv, tu = torch.linalg.eigh(tR)
                vals, vecs = tv.cpu().numpy(), tu.cpu().numpy()
            else:
                vals, vecs = eigh(R_sym, check_finite=False)
            vecs = _canonicalize_signs(vecs, inplace=True)
            is_isolated = np.zeros(p, dtype=bool)
            if vals.size > 1 and not bool(np.all(vals[:-1] <= vals[1:])):
                ord_e = np.argsort(vals, kind="mergesort")
                vals = vals[ord_e]
                vecs = vecs[:, ord_e]
        else:
            vals = np.empty(p, dtype=np.float64)
            vecs = np.zeros((p, p), dtype=np.float64)
            is_isolated = np.zeros(p, dtype=bool)
            if n_cpl > 0:
                R_sub = np.ascontiguousarray(R_sym[np.ix_(cpl_idx, cpl_idx)], dtype=np.float64)
                use_cuda = _want_cuda(device, n_cpl)
                if use_cuda:
                    _check_cuda_vram(p, n_cpl, device)
                    import torch
                    tR = torch.from_numpy(R_sub).to(device="cuda", dtype=torch.float64)
                    tv, tu = torch.linalg.eigh(tR)
                    vs, us = tv.cpu().numpy(), tu.cpu().numpy()
                else:
                    vs, us = eigh(R_sub, check_finite=False)
                us = _canonicalize_signs(us, inplace=True)
                vals[:n_cpl] = vs
                vecs[np.ix_(cpl_idx, np.arange(n_cpl))] = us
            vals[n_cpl:] = 1.0
            vecs[iso_idx, np.arange(n_cpl, p)] = 1.0
            is_isolated[n_cpl:] = True
            # Keep ascending eigenvalue order (stable so isolated variants keep canonical index order)
            ord_e = np.argsort(vals, kind="mergesort")
            vals = vals[ord_e]
            vecs = vecs[:, ord_e]
            is_isolated = is_isolated[ord_e]
        lam_min_raw = float(vals[0])
        lam = np.maximum(vals, 0.0)
        tol_pos = 1e-10 * max(1.0, float(lam[-1]))
        rank_pos = int(np.sum(lam > tol_pos))
        # Smooth Galwey effective number of independent tests: (sum sqrt(lam))^2 / sum(lam)
        lam_meff = np.where(lam > tol_pos, lam, 0.0)
        lam_sum = float(np.sum(lam_meff))
        if lam_sum > 0.0:
            m_eff = float((np.sum(np.sqrt(lam_meff))) ** 2 / lam_sum)
        else:
            m_eff = float(p)
        m_eff = float(np.clip(m_eff, 1.0, float(p)))
        spec = SpectralLD(
            R=R_sym,
            U=vecs,
            U2=vecs * vecs,
            lam=lam,
            is_isolated=is_isolated,
            lam_min_raw=lam_min_raw,
            m_eff=m_eff,
            rank_pos=max(1, rank_pos),
            p=p,
        )

    _cache_put(key, spec)
    return spec



def spectral_variance(
    lam: np.ndarray,
    sigma2: float,
    s: float,
    tau2: float,
    a_res: float = 0.0,
) -> np.ndarray:
    """Compute diagonal eigenvalues d_k of Sigma = sigma2*((1-s)*R + s*I) + a_res*R*(I+R)^{-1} + tau2*R^2."""
    d = sigma2 * ((1.0 - s) * lam + s) + tau2 * (lam * lam)
    if a_res != 0.0:
        lp = np.maximum(lam, 0.0)
        d = d + a_res * ((4.0 * lp) / ((1.0 + lp) * (1.0 + lp)))
    return np.maximum(d, 1e-12)


def spectral_variance_scalar(
    lam_val: float,
    sigma2: float,
    s: float,
    tau2: float,
    a_res: float = 0.0,
) -> float:
    """Scalar version of spectral_variance for implicit tail/nullspace modes."""
    d = sigma2 * ((1.0 - s) * lam_val + s) + tau2 * (lam_val * lam_val)
    if a_res != 0.0:
        lp = max(0.0, float(lam_val))
        d = d + a_res * ((4.0 * lp) / ((1.0 + lp) * (1.0 + lp)))
    return max(float(d), 1e-12)


def apply_isolated_ld_variance(
    spec: SpectralLD,
    dv: np.ndarray,
    lam_clean: np.ndarray,
    uz: np.ndarray,
    sigma2: float,
    s: float,
    z_vec: np.ndarray | None = None,
    a_res: float = 0.0,
) -> np.ndarray:
    """Add continuous exchangeable unobserved-LD variance to isolated (monomorphic) variants.

    Weights coupled-block excess signal energy ``sig_cpl = max(0, mean(z_cpl^2) - 1)``
    by the exact coupled-mode mismatch variance fraction
    ``w_mis = mean(clip((sigma2*s + a_res*4*lam/(1+lam)^2) / d_cpl, 0, 1))``,
    vanishing identically when ``s == 0`` and ``a_res == 0``.
    """
    iso_m = spec.is_isolated
    if not np.any(iso_m):
        return dv
    cpl_m = ~iso_m
    cpl_pos = cpl_m & (lam_clean > 0.0)
    if not np.any(cpl_pos):
        return dv
    if spec.is_thin and z_vec is not None:
        n_cpl = max(1, int(spec.p - int(np.sum(iso_m))))
        z_cpl = z_vec - spec.U[:, iso_m] @ uz[iso_m]
        sig_cpl = max(0.0, float(np.dot(z_cpl, z_cpl)) / float(n_cpl) - 1.0)
    else:
        sig_cpl = max(0.0, float(np.mean(uz[cpl_m] * uz[cpl_m])) - 1.0)
    if sig_cpl <= 0.0:
        return dv
    mis_num = sigma2 * s + (a_res * ((4.0 * lam_clean[cpl_pos]) / ((1.0 + lam_clean[cpl_pos]) * (1.0 + lam_clean[cpl_pos]))) if a_res != 0.0 else 0.0)
    w_mis = float(np.mean(np.clip(mis_num / dv[cpl_pos], 0.0, 1.0)))
    if w_mis <= 0.0:
        return dv
    out = dv.copy()
    out[iso_m] = out[iso_m] + w_mis * sig_cpl
    return out


def logsumexp_1d(x: np.ndarray) -> float:
    """Numerically stable logsumexp for a 1D array."""
    if x.size == 0:
        return -np.inf
    m = float(np.max(x))
    if not np.isfinite(m):
        return m
    return m + float(np.log(np.sum(np.exp(x - m))))


def softmax_1d(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax for a 1D array."""
    m = float(np.max(x))
    if not np.isfinite(m):
        return np.full_like(x, 1.0 / max(1, x.size), dtype=np.float64)
    ex = np.exp(x - m)
    s = float(np.sum(ex))
    if s <= 0.0 or not np.isfinite(s):
        return np.full_like(x, 1.0 / max(1, x.size), dtype=np.float64)
    return ex / s


def sigmoid(x: float) -> float:
    """Numerically stable scalar sigmoid."""
    if x >= 0.0:
        ex = float(np.exp(-x))
        return 1.0 / (1.0 + ex)
    ex = float(np.exp(x))
    return ex / (1.0 + ex)


def pool_nullspace_summary(
    lam: np.ndarray,
    q: np.ndarray,
    lam_min_raw: float = 0.0,
    is_isolated: np.ndarray | None = None,
    n_null_implicit: int = 0,
    q_null_implicit: float = 0.0,
    lam_tail: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, bool, float, int]:
    """Pool explicit and implicit ker(R) nullspace energies; return (lam_out, q_out, has_null, q0_bar, d0_imp)."""
    lam_arr = np.asarray(lam, dtype=np.float64)
    q_out = np.maximum(np.asarray(q, dtype=np.float64), 0.0).copy()
    k = lam_arr.shape[0]
    if k == 0 and n_null_implicit == 0:
        return lam_arr.copy(), q_out, False, 0.0, 0
    lam_max = max(1e-12, float(np.max(lam_arr)) if k > 0 else 1.0)
    tol_null = max(1e-5 * lam_max, max(0.0, -float(lam_min_raw)))
    lam_out = np.where(lam_arr <= tol_null, 0.0, lam_arr)
    if is_isolated is not None:
        lam_out = np.where(np.asarray(is_isolated, dtype=bool), lam_arr, lam_out)

    null = lam_out == 0.0
    if is_isolated is not None:
        null = null & (~np.asarray(is_isolated, dtype=bool))
    d0_exp = int(np.sum(null))
    d0_imp = int(n_null_implicit) if (n_null_implicit > 0 and lam_tail <= tol_null) else 0
    d0_tot = d0_exp + d0_imp
    q_imp = max(0.0, float(q_null_implicit)) if n_null_implicit > 0 else 0.0

    q0_bar = 0.0
    has_null = False
    if d0_tot > 0:
        q0_sum = float(np.sum(q_out[null])) + (q_imp if d0_imp > 0 else 0.0)
        q0_bar = q0_sum / float(d0_tot)
        if d0_exp > 0:
            q_out[null] = q0_bar
        has_null = True
    return lam_out, q_out, has_null, q0_bar, d0_imp



# Exact Gaussian-consistency scale for Student-t (nu=3) scale-mixture MLE:
# unique s* where E_{Z~N(0,1)}[4 Z^2 / (3 s* + Z^2)] = 1.
_STUDENT_T3_GAUSS_SCALE = 0.6296619811716412


@lru_cache(maxsize=4096)
def _student_t3_mult_scale(m: int) -> float:
    """Exact Gaussian-consistent scale s_m for m pooled modes under multivariate Student-t (nu = 3m).

    Solves E_{Q ~ chi2_m}[4 * (Q / m) / (3 * s_m + Q / m)] = 1 via self-normalized
    shifted log-Gamma quadrature and Newton iteration. Equals _STUDENT_T3_GAUSS_SCALE at m = 1
    and converges smoothly to 1 - 1/(2m) -> 1 as m -> inf with zero discontinuity.
    """
    if m <= 1:
        return _STUDENT_T3_GAUSS_SCALE
    a = 0.5 * float(m)
    sa = math.sqrt(a)
    y_lo = -max(14.0, 38.0 / sa)
    y = np.linspace(y_lo, 14.0, 193, dtype=np.float64)
    t = y / sa
    lp = a * (t - np.expm1(t))
    w = np.where(lp > -700.0, np.exp(np.maximum(lp, -700.0)), 0.0)
    w /= float(np.sum(w))
    qb = np.exp(t)
    s = 1.0 - 0.5 / float(m)
    for _ in range(12):
        inv = 1.0 / (3.0 * s + qb)
        f = float(np.dot(w, 4.0 * qb * inv)) - 1.0
        if abs(f) < 1e-15:
            break
        df = -12.0 * float(np.dot(w, qb * inv * inv))
        s -= f / df
    return float(s)


def _solve_spd_small(
    H: tuple[tuple[float, ...], ...],
    g: tuple[float, ...],
    free_idx: list[int],
) -> tuple[float, ...] | None:
    """Direct exact Cholesky/Cramer solve for 1x1..4x4 SPD systems (zero np.ix_ overhead)."""
    k = len(free_idx)
    if k == 1:
        i0 = free_idx[0]
        h00 = H[i0][i0] + 1e-13
        if h00 <= 0.0:
            return None
        return (-g[i0] / h00,)
    if k == 2:
        i0, i1 = free_idx[0], free_idx[1]
        a = H[i0][i0] + 1e-13
        b = H[i0][i1]
        d = H[i1][i1] + 1e-13
        det = a * d - b * b
        if a <= 0.0 or det <= 1e-24 * max(1.0, a * d):
            return None
        inv_det = 1.0 / det
        g0, g1 = -g[i0], -g[i1]
        return ((d * g0 - b * g1) * inv_det, (-b * g0 + a * g1) * inv_det)
    if k == 3:
        i0, i1, i2 = free_idx[0], free_idx[1], free_idx[2]
        a00 = H[i0][i0] + 1e-13
        a01 = H[i0][i1]
        a02 = H[i0][i2]
        a11 = H[i1][i1] + 1e-13
        a12 = H[i1][i2]
        a22 = H[i2][i2] + 1e-13
        if a00 <= 0.0:
            return None
        l00 = math.sqrt(a00)
        l10 = a01 / l00
        d1 = a11 - l10 * l10
        if d1 <= 1e-24 * max(1.0, a11):
            return None
        l11 = math.sqrt(d1)
        l20 = a02 / l00
        l21 = (a12 - l20 * l10) / l11
        d2 = a22 - l20 * l20 - l21 * l21
        if d2 <= 1e-24 * max(1.0, a22):
            return None
        l22 = math.sqrt(d2)
        y0 = -g[i0] / l00
        y1 = (-g[i1] - l10 * y0) / l11
        y2 = (-g[i2] - l20 * y0 - l21 * y1) / l22
        x2 = y2 / l22
        x1 = (y1 - l21 * x2) / l11
        x0 = (y0 - l10 * x1 - l20 * x2) / l00
        return (x0, x1, x2)
    a00 = H[0][0] + 1e-13
    a01 = H[0][1]
    a02 = H[0][2]
    a03 = H[0][3]
    a11 = H[1][1] + 1e-13
    a12 = H[1][2]
    a13 = H[1][3]
    a22 = H[2][2] + 1e-13
    a23 = H[2][3]
    a33 = H[3][3] + 1e-13
    if a00 <= 0.0:
        return None
    l00 = math.sqrt(a00)
    l10 = a01 / l00
    d1 = a11 - l10 * l10
    if d1 <= 1e-24 * max(1.0, a11):
        return None
    l11 = math.sqrt(d1)
    l20 = a02 / l00
    l21 = (a12 - l20 * l10) / l11
    d2 = a22 - l20 * l20 - l21 * l21
    if d2 <= 1e-24 * max(1.0, a22):
        return None
    l22 = math.sqrt(d2)
    l30 = a03 / l00
    l31 = (a13 - l30 * l10) / l11
    l32 = (a23 - l30 * l20 - l31 * l21) / l22
    d3 = a33 - l30 * l30 - l31 * l31 - l32 * l32
    if d3 <= 1e-24 * max(1.0, a33):
        return None
    l33 = math.sqrt(d3)
    y0 = -g[0] / l00
    y1 = (-g[1] - l10 * y0) / l11
    y2 = (-g[2] - l20 * y0 - l21 * y1) / l22
    y3 = (-g[3] - l30 * y0 - l31 * y1 - l32 * y2) / l33
    x3 = y3 / l33
    x2 = (y2 - l32 * x3) / l22
    x1 = (y1 - l21 * x2 - l31 * x3) / l11
    x0 = (y0 - l10 * x1 - l20 * x2 - l30 * x3) / l00
    return (x0, x1, x2, x3)




def _student_t3_scale_continuous(nu: float) -> float:
    """Exact Gaussian-consistent scale s(nu) for continuous nu >= 1 under Gamma(nu/2, 2/nu)."""
    if nu <= 1.0 + 1e-12:
        return _STUDENT_T3_GAUSS_SCALE
    a = 0.5 * float(nu)
    sa = math.sqrt(a)
    y_lo = -max(14.0, 38.0 / sa)
    y = np.linspace(y_lo, 14.0, 193, dtype=np.float64)
    t = y / sa
    lp = a * (t - np.expm1(t))
    w = np.where(lp > -700.0, np.exp(np.maximum(lp, -700.0)), 0.0)
    w /= float(np.sum(w))
    qb = np.exp(t)
    s = 1.0 - 0.5 / float(nu)
    for _ in range(12):
        inv = 1.0 / (3.0 * s + qb)
        f = float(np.dot(w, 4.0 * qb * inv)) - 1.0
        if abs(f) < 1e-15:
            break
        df = -12.0 * float(np.dot(w, qb * inv * inv))
        s -= f / df
    return float(s)


# 65-node Chebyshev interpolant of s(nu) on t = 1/nu in [0, 1]
# (max error <= 1.73e-8 at nu = 1.024, <= 5.5e-11 for nu >= 2, and 0.0 at nu = 1).
_T3_CHEB_N = 64
_T3_CHEB_T = 0.5 * (1.0 - np.cos(math.pi * np.arange(_T3_CHEB_N + 1) / _T3_CHEB_N))
_T3_CHEB_VALS = np.array(
    [1.0 if t <= 1e-15 else _student_t3_scale_continuous(1.0 / float(t)) for t in _T3_CHEB_T],
    dtype=np.float64,
)
_T3_CHEB_COEF = np.fft.rfft(np.concatenate([_T3_CHEB_VALS, _T3_CHEB_VALS[-2:0:-1]])).real / _T3_CHEB_N
_T3_CHEB_COEF[0] *= 0.5
_T3_CHEB_COEF[-1] *= 0.5


def _chi2_median_vec(nu: np.ndarray) -> np.ndarray:
    """Exact median of chi2_nu / nu = Gamma(nu/2, 2/nu) for continuous nu >= 1.

    Equals _CHI2_1_MEDIAN = 0.454936423119572 at nu = 1 and converges smoothly as 1 - 2/(3*nu) -> 1.
    """
    from scipy.special import gammaincinv

    nv = np.maximum(np.asarray(nu, dtype=np.float64), 1.0)
    return (2.0 * gammaincinv(0.5 * nv, 0.5)) / nv


def _student_t3_scale_vec(nu: np.ndarray) -> np.ndarray:
    """Vectorized exact Gaussian-consistent scale s(nu) for continuous nu >= 1."""
    inv_nu = np.clip(1.0 / np.maximum(np.asarray(nu, dtype=np.float64), 1.0), 0.0, 1.0)
    x = 1.0 - 2.0 * inv_nu
    b1 = np.zeros_like(x)
    b2 = np.zeros_like(x)
    two_x = 2.0 * x
    for c in _T3_CHEB_COEF[:0:-1]:
        b0 = two_x * b1 - b2 + float(c)
        b2 = b1
        b1 = b0
    return x * b1 - b2 + float(_T3_CHEB_COEF[0])


def matern32_pool_log_lam(
    lam: np.ndarray,
    arrs: list[np.ndarray],
    h: float | None = None,
    use_native: bool = True,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Exact O(m) C^1-smooth Matern-3/2 kernel pooling in log(lam) with canonical bandwidth h = m^(-3/2).

    Computes K(x_i, x_j) = (1 + |x_i - x_j|/h) exp(-|x_i - x_j|/h) for x_i = log(lam_i).
    Exactly O(m)-invariant on repeated eigenspaces and O((eps/h)^2) on near-degenerate gaps,
    returning (pooled_arrs, nu_eff) where nu_eff_i = (sum_j K_ij)^2 / (sum_j K_ij^2).
    """
    m = lam.size
    if m <= 1:
        return [a.astype(np.float64, copy=True) for a in arrs], np.ones(m, dtype=np.float64)
    ord_i = np.argsort(lam, kind="mergesort")
    x = np.ascontiguousarray(np.log(np.maximum(lam[ord_i], 1e-300)), dtype=np.float64)
    inv_h = (float(m) * math.sqrt(float(m))) if h is None else (1.0 / float(h))
    k_n = len(arrs)
    F = np.empty((m, k_n + 1), dtype=np.float64)
    F[:, 0] = 1.0
    for idx_a, a in enumerate(arrs):
        F[:, idx_a + 1] = a[ord_i]

    inv_ord = np.empty(m, dtype=np.int64)
    inv_ord[ord_i] = np.arange(m, dtype=np.int64)

    if use_native and _native.native_available():
        nat = _native.matern32_pool(x, F, inv_h)
        if nat is not None:
            f_out, nu_ord = nat
            return [f_out[inv_ord, j + 1].copy() for j in range(k_n)], nu_ord[inv_ord]

    S0L = np.zeros_like(F)
    S1L = np.zeros_like(F)
    S0L[0] = F[0]
    Q0L = np.zeros(m, dtype=np.float64)
    Q1L = np.zeros(m, dtype=np.float64)
    Q2L = np.zeros(m, dtype=np.float64)
    Q0L[0] = 1.0
    for i in range(1, m):
        dt = (x[i] - x[i - 1]) * inv_h
        e = math.exp(-dt)
        S0L[i] = e * S0L[i - 1] + F[i]
        S1L[i] = e * (S1L[i - 1] + dt * S0L[i - 1])
        e2 = e * e
        Q0L[i] = e2 * Q0L[i - 1] + 1.0
        Q1L[i] = e2 * (Q1L[i - 1] + dt * Q0L[i - 1])
        Q2L[i] = e2 * (Q2L[i - 1] + 2.0 * dt * Q1L[i - 1] + dt * dt * Q0L[i - 1])

    S0R = np.zeros_like(F)
    S1R = np.zeros_like(F)
    Q0R = np.zeros(m, dtype=np.float64)
    Q1R = np.zeros(m, dtype=np.float64)
    Q2R = np.zeros(m, dtype=np.float64)
    for i in range(m - 2, -1, -1):
        dt = (x[i + 1] - x[i]) * inv_h
        e = math.exp(-dt)
        t0 = S0R[i + 1] + F[i + 1]
        S0R[i] = e * t0
        S1R[i] = e * (S1R[i + 1] + dt * t0)
        e2 = e * e
        a0 = Q0R[i + 1] + 1.0
        a1 = Q1R[i + 1] + dt * a0
        a2 = Q2R[i + 1] + 2.0 * dt * Q1R[i + 1] + dt * dt * a0
        Q0R[i] = e2 * a0
        Q1R[i] = e2 * a1
        Q2R[i] = e2 * a2

    K_sum = S0L + S1L + S0R + S1R
    denom = np.maximum(K_sum[:, 0], 1e-30)
    K2_sum = (Q0L + 2.0 * Q1L + Q2L) + (Q0R + 2.0 * Q1R + Q2R)
    nu_ord = (denom * denom) / np.maximum(K2_sum, 1e-30)
    out_arrs = [(K_sum[:, j + 1] / denom)[inv_ord] for j in range(k_n)]
    return out_arrs, nu_ord[inv_ord]


def fit_spectral_basis_is(
    lam: np.ndarray,
    q: np.ndarray,
    w: np.ndarray,
    allow_tau: bool = True,
    is_null: np.ndarray | None = None,
    robust: bool = False,
    p_tot: float | None = None,
    allow_res: bool = True,
    use_native: bool = True,
) -> np.ndarray:
    """Exact Itakura-Saito MLE (or Gaussian-consistent Student-t nu=3 MLE) for:
        d = a0 + a1 * (lam + u * c(K * a0) * 4 * lam / (1 + lam)^2) + tau2 * lam^2,
        c(x) = x^2 / (1 + x^2),  K = p_tot,  u in [0, 1],
    with exact physical bounds: a0 >= 0, u in [0, 1], a1 >= 1, tau2 >= 0.
    Vanishes smoothly with zero slope at a0 = 0 (c(0) = c'(0) = 0), eliminating
    spurious resolvent variance on matched LD while preserving full Stieltjes-resolvent
    power under finite-sample / out-of-sample LD mismatch.
    Returns [a0, a_res, a1] (or [a0, a_res, a1, tau2] if allow_tau).
    """
    w_tot = max(1e-12, float(np.sum(w)))
    K = float(p_tot) if p_tot is not None else w_tot
    wn_all = w / w_tot
    c3 = 3.0 * _STUDENT_T3_GAUSS_SCALE

    # Split pooled ker(R) null modes into an exact scalar pair (w0_n, q0_n) to avoid
    # per-iteration np.where over positive modes.
    has_null = is_null is not None and bool(np.any(is_null))
    if has_null:
        null_m = np.asarray(is_null, dtype=bool)
        pos_m = ~null_m
        w0_n = float(np.sum(wn_all[null_m]))
        q0_n = float(np.sum(wn_all[null_m] * q[null_m])) / max(1e-18, w0_n)
        lp = lam[pos_m]
        qp = q[pos_m]
        wnp = wn_all[pos_m]
        wp_raw = w[pos_m]
    else:
        w0_n = 0.0
        q0_n = 0.0
        lp = lam
        qp = q
        wnp = wn_all
        wp_raw = w

    c3_is_vec = False
    lp2_in: np.ndarray | None = None
    res_in: np.ndarray | None = (4.0 * lp) / ((1.0 + lp) * (1.0 + lp))
    if robust and wp_raw.size > 0:
        unit_m = wp_raw <= 1.5
        c3_v = np.full(wp_raw.shape, c3, dtype=np.float64)
        lp_m = lp.astype(np.float64, copy=True)
        qp_m = qp.astype(np.float64, copy=True)
        lp2_m = lp_m * lp_m
        res_m = (4.0 * lp_m) / ((1.0 + lp_m) * (1.0 + lp_m))
        if int(np.sum(unit_m)) >= 2:
            lu = lp[unit_m]
            (qb_u, lb_u, l2b_u, rb_u), nu_u = matern32_pool_log_lam(
                lu, [qp[unit_m], lu, lu * lu, (4.0 * lu) / ((1.0 + lu) * (1.0 + lu))], use_native=use_native,
            )
            lp_m[unit_m] = lb_u
            qp_m[unit_m] = qb_u
            lp2_m[unit_m] = l2b_u
            res_m[unit_m] = rb_u
            c3_v[unit_m] = 3.0 * _student_t3_scale_vec(nu_u)
        for j_m in np.flatnonzero(~unit_m):
            c3_v[j_m] = 3.0 * _student_t3_mult_scale(max(2, int(round(float(wp_raw[j_m])))))
        lp = lp_m
        qp = qp_m
        lp2_in = lp2_m
        res_in = res_m
        c3 = c3_v
        c3_is_vec = True

    if use_native and _native.native_available():
        c3_arr = c3 if c3_is_vec else np.array([float(c3)], dtype=np.float64)
        lp2_nat = (lp * lp) if lp2_in is None else lp2_in
        th_nat = _native.fit_spectral_is(
            lp, qp, wnp, c3_arr, has_null, w0_n, q0_n, w_tot, K,
            allow_tau, robust, allow_res, c3_is_vec,
            lp2=lp2_nat, res_b=res_in,
        )
        if th_nat is not None:
            return th_nat

    wnp_q = wnp * qp
    lp_sq = lp * lp
    lp2 = lp_sq if lp2_in is None else lp2_in
    lp3 = lp * lp2
    lp4 = lp2 * lp2
    res_b = ((4.0 * lp) / ((1.0 + lp) * (1.0 + lp))) if res_in is None else res_in

    def _cap(a0: float) -> tuple[float, float]:
        x = K * a0
        x2 = x * x
        inv1 = 1.0 / (1.0 + x2)
        return x2 * inv1, (2.0 * K * x) * (inv1 * inv1)

    def _run_newton_3(x3_init: np.ndarray, use_tau: bool) -> tuple[np.ndarray, float]:
        nc3 = 3 if use_tau else 2
        a0 = max(float(x3_init[0]), 0.0)
        a1 = max(float(x3_init[1]), 1.0)
        t2 = max(float(x3_init[2]), 0.0) if use_tau else 0.0

        def _ob3(v0: float, v1: float, v2: float) -> float:
            d = v0 + v1 * lp + (v2 * lp2 if use_tau else 0.0)
            np.maximum(d, 1e-12, out=d)
            if not robust:
                f0 = float(np.dot(wnp, np.log(d)) + np.dot(wnp_q, 1.0 / d))
            else:
                f0 = float(np.dot(wnp, np.log(d) + 4.0 * np.log1p(qp / (c3 * d))))
            if has_null:
                d0 = max(v0, 1e-12)
                f0 += w0_n * (math.log(d0) + q0_n / d0)
            return f0

        def _ev3(v0: float, v1: float, v2: float, use_fi: bool = False) -> tuple[float, tuple[float, ...], tuple[tuple[float, ...], ...]]:
            d = v0 + v1 * lp + (v2 * lp2 if use_tau else 0.0)
            np.maximum(d, 1e-12, out=d)
            inv = 1.0 / d
            inv2 = inv * inv
            if not robust:
                f0 = float(np.dot(wnp, np.log(d)) + np.dot(wnp_q, inv))
                g_w = wnp * inv - wnp_q * inv2
                hw = (wnp * inv2) if use_fi else (wnp * (2.0 * qp * inv - 1.0) * inv2)
            else:
                qd = qp * inv
                den = c3 + qd
                inv_den = 1.0 / den
                f0 = float(np.dot(wnp, np.log(d) + 4.0 * np.log1p(qd / c3)))
                g_w = wnp * inv * (1.0 - 4.0 * qd * inv_den)
                hw = wnp * inv2 * (4.0 * qd * (2.0 * c3 + qd) * (inv_den * inv_den) - 1.0)
                if use_fi:
                    np.maximum(hw, 1e-14, out=hw)
            g0_0 = float(g_w.sum())
            g0_1 = float(np.dot(g_w, lp))
            h00 = float(hw.sum())
            h01 = float(np.dot(hw, lp))
            h11 = float(np.dot(hw, lp_sq))
            if has_null:
                d0 = max(v0, 1e-12)
                inv0 = 1.0 / d0
                f0 += w0_n * (math.log(d0) + q0_n * inv0)
                g0_0 += w0_n * (inv0 - q0_n * inv0 * inv0)
                h00 += (w0_n * inv0 * inv0) if use_fi else (w0_n * (2.0 * q0_n * inv0 - 1.0) * inv0 * inv0)
            if use_tau:
                g0_2 = float(np.dot(g_w, lp2))
                h02 = float(np.dot(hw, lp2))
                h12 = float(np.dot(hw, lp3))
                h22 = float(np.dot(hw, lp4))
                return f0, (g0_0, g0_1, g0_2), ((h00, h01, h02), (h01, h11, h12), (h02, h12, h22))
            return f0, (g0_0, g0_1), ((h00, h01), (h01, h11))

        f0 = _ob3(a0, a1, t2)
        g: tuple[float, ...] = (0.0, 0.0, 0.0) if use_tau else (0.0, 0.0)
        free_idx: list[int] = []
        for _ in range(25):
            f0, g, H = _ev3(a0, a1, t2, use_fi=False)
            free_idx = []
            if a0 > 1e-13 or g[0] < 0.0:
                free_idx.append(0)
            if a1 > 1.0 + 1e-13 or g[1] < 0.0:
                free_idx.append(1)
            if use_tau and (t2 > 1e-13 or g[2] < 0.0):
                free_idx.append(2)
            if not free_idx or max(abs(g[i]) for i in free_idx) < 1e-12:
                break
            sf = _solve_spd_small(H, g, free_idx)
            if sf is None or sum(g[i] * sv for i, sv in zip(free_idx, sf)) >= 0.0:
                _, _, H_fi = _ev3(a0, a1, t2, use_fi=True)
                sf = _solve_spd_small(H_fi, g, free_idx)
                if sf is None:
                    break
            s0 = s1 = s2 = 0.0
            for idx_i, sv in zip(free_idx, sf):
                if idx_i == 0:
                    s0 = sv
                elif idx_i == 1:
                    s1 = sv
                else:
                    s2 = sv
            alpha = 1.0
            accepted = False
            while alpha > 1e-8:
                n0 = max(a0 + alpha * s0, 0.0)
                n1 = max(a1 + alpha * s1, 1.0)
                n2 = max(t2 + alpha * s2, 0.0) if use_tau else 0.0
                fn = _ob3(n0, n1, n2)
                if fn <= f0 - 1e-15 or (fn <= f0 + 1e-14 * max(1.0, abs(f0)) and max(abs(n0 - a0), abs(n1 - a1), abs(n2 - t2)) < 1e-7):
                    a0, a1, t2, f0 = n0, n1, n2, fn
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                break
        x3 = np.array([a0, a1, t2][:nc3], dtype=np.float64)
        if free_idx and max(abs(g[i]) for i in free_idx) >= 1e-10:
            from scipy.optimize import minimize
            lb3 = np.array([0.0, 1.0, 0.0][:nc3], dtype=np.float64)
            def _fg3(xv: np.ndarray) -> tuple[float, np.ndarray]:
                fv, gv, _ = _ev3(float(xv[0]), float(xv[1]), float(xv[2]) if use_tau else 0.0, use_fi=True)
                return fv, np.array(gv, dtype=np.float64)
            bnds3 = [(0.0, None), (1.0, None)] + ([(0.0, None)] if use_tau else [])
            r3 = minimize(_fg3, x3, jac=True, method="L-BFGS-B", bounds=bnds3, options={"maxiter": 80, "ftol": 1e-15, "gtol": 1e-13})
            if np.all(np.isfinite(r3.x)):
                xc = np.maximum(r3.x, lb3)
                fc = _ob3(float(xc[0]), float(xc[1]), float(xc[2]) if use_tau else 0.0)
                if fc <= f0:
                    x3 = xc
                    f0 = fc
        return x3, f0

    def _solve_3_mode(use_tau: bool, warm3: np.ndarray | None = None) -> tuple[np.ndarray, float]:
        nc3 = 3 if use_tau else 2
        if warm3 is not None:
            return _run_newton_3(warm3, use_tau)
        t0_init = max(q0_n, 1e-6) if has_null else 1e-3
        t0, t1, t2 = t0_init, 1.0, (1e-4 if use_tau else 0.0)
        for _ in range(5):
            d = t0 + t1 * lp + (t2 * lp2 if use_tau else 0.0)
            np.maximum(d, 1e-12, out=d)
            inv = 1.0 / d
            if robust:
                qe = qp * (4.0 / (c3 + qp * inv))
                w_num = wnp * qe * (inv * inv)
            else:
                w_num = wnp_q * (inv * inv)
            w_den = wnp * inv
            num0 = float(w_num.sum())
            den0 = float(w_den.sum())
            if has_null:
                d0 = max(t0, 1e-12)
                inv0 = 1.0 / d0
                num0 += w0_n * q0_n * inv0 * inv0
                den0 += w0_n * inv0
            t0 *= math.sqrt(max(num0, 0.0) / max(den0, 1e-18))
            t1 *= math.sqrt(max(float(np.dot(w_num, lp)), 0.0) / max(float(np.dot(w_den, lp)), 1e-18))
            if t1 < 1.0:
                t1 = 1.0
            if use_tau:
                t2 *= math.sqrt(max(float(np.dot(w_num, lp2)), 0.0) / max(float(np.dot(w_den, lp2)), 1e-18))
        x_best, f_best = _run_newton_3(np.array([t0, t1, t2][:nc3], dtype=np.float64), use_tau)
        if use_tau:
            # Second polygenic start avoids non-convex t2=0 local minimum trap
            mom_t2 = max(0.0, float(np.dot(wnp, qp - lp))) / max(1e-12, float(np.dot(wnp, lp2)))
            t2_b = max(0.05, min(10.0, mom_t2))
            x_b, f_b = _run_newton_3(np.array([t0_init, 1.0, t2_b], dtype=np.float64), True)
            if f_b < f_best:
                x_best, f_best = x_b, f_b
        return x_best, f_best

    def _fit_4_mode(use_tau: bool, warm3: np.ndarray | None = None) -> tuple[np.ndarray, float]:
        nc_m = 4 if use_tau else 3
        x3, f3 = _solve_3_mode(use_tau, warm3=warm3)
        c3_val, _ = _cap(float(x3[0]))
        a0_3, a1_3 = float(x3[0]), float(x3[1])
        t2_3 = float(x3[2]) if use_tau else 0.0
        if c3_val <= 1e-6:
            out = np.empty(nc_m, dtype=np.float64)
            out[0] = a0_3
            out[1] = 0.0
            out[2] = a1_3
            if use_tau:
                out[3] = t2_3
            return out, f3
        d3 = a0_3 + a1_3 * lp + (t2_3 * lp2 if use_tau else 0.0)
        np.maximum(d3, 1e-12, out=d3)
        inv3 = 1.0 / d3
        if not robust:
            g_w3 = wnp * inv3 - wnp_q * (inv3 * inv3)
        else:
            qd3 = qp * inv3
            g_w3 = wnp * inv3 * (1.0 - 4.0 * qd3 / (c3 + qd3))
        if float(np.dot(g_w3, (a1_3 * c3_val) * res_b)) >= 0.0:
            out = np.empty(nc_m, dtype=np.float64)
            out[0] = a0_3
            out[1] = 0.0
            out[2] = a1_3
            if use_tau:
                out[3] = t2_3
            return out, f3

        def _ob4(v0: float, v1: float, v2: float, v3: float) -> float:
            c, _ = _cap(v0)
            d = v0 + v2 * (lp + (v1 * c) * res_b) + (v3 * lp2 if use_tau else 0.0)
            np.maximum(d, 1e-12, out=d)
            if not robust:
                f0 = float(np.dot(wnp, np.log(d)) + np.dot(wnp_q, 1.0 / d))
            else:
                f0 = float(np.dot(wnp, np.log(d) + 4.0 * np.log1p(qp / (c3 * d))))
            if has_null:
                d0 = max(v0, 1e-12)
                f0 += w0_n * (math.log(d0) + q0_n / d0)
            return f0

        def _ev4(v0: float, v1: float, v2: float, v3: float, use_fi: bool = False) -> tuple[float, tuple[float, ...], tuple[tuple[float, ...], ...]]:
            c, dc = _cap(v0)
            lg = lp + (v1 * c) * res_b
            d = v0 + v2 * lg + (v3 * lp2 if use_tau else 0.0)
            np.maximum(d, 1e-12, out=d)
            inv = 1.0 / d
            inv2 = inv * inv
            if not robust:
                f0 = float(np.dot(wnp, np.log(d)) + np.dot(wnp_q, inv))
                g_w = wnp * inv - wnp_q * inv2
                hw = (wnp * inv2) if use_fi else (wnp * (2.0 * qp * inv - 1.0) * inv2)
            else:
                qd = qp * inv
                den = c3 + qd
                inv_den = 1.0 / den
                f0 = float(np.dot(wnp, np.log(d) + 4.0 * np.log1p(qd / c3)))
                g_w = wnp * inv * (1.0 - 4.0 * qd * inv_den)
                hw = wnp * inv2 * (4.0 * qd * (2.0 * c3 + qd) * (inv_den * inv_den) - 1.0)
                if use_fi:
                    np.maximum(hw, 1e-14, out=hw)
            j0 = 1.0 + (v2 * v1 * dc) * res_b
            j1 = (v2 * c) * res_b
            j2 = lg
            g0_0 = float(np.dot(g_w, j0))
            g0_1 = float(np.dot(g_w, j1))
            g0_2 = float(np.dot(g_w, j2))
            hw_j0 = hw * j0
            hw_j1 = hw * j1
            hw_j2 = hw * j2
            h00 = float(np.dot(hw_j0, j0))
            h01 = float(np.dot(hw_j0, j1))
            h02 = float(np.dot(hw_j0, j2))
            h11 = float(np.dot(hw_j1, j1))
            h12 = float(np.dot(hw_j1, j2))
            h22 = float(np.dot(hw_j2, j2))
            if has_null:
                d0 = max(v0, 1e-12)
                inv0 = 1.0 / d0
                f0 += w0_n * (math.log(d0) + q0_n * inv0)
                g0_0 += w0_n * (inv0 - q0_n * inv0 * inv0)
                h00 += (w0_n * inv0 * inv0) if use_fi else (w0_n * (2.0 * q0_n * inv0 - 1.0) * inv0 * inv0)
            if use_tau:
                g0_3 = float(np.dot(g_w, lp2))
                h03 = float(np.dot(hw_j0, lp2))
                h13 = float(np.dot(hw_j1, lp2))
                h23 = float(np.dot(hw_j2, lp2))
                h33 = float(np.dot(hw, lp4))
                return f0, (g0_0, g0_1, g0_2, g0_3), (
                    (h00, h01, h02, h03),
                    (h01, h11, h12, h13),
                    (h02, h12, h22, h23),
                    (h03, h13, h23, h33),
                )
            return f0, (g0_0, g0_1, g0_2), ((h00, h01, h02), (h01, h11, h12), (h02, h12, h22))

        v0 = max(a0_3, 0.0)
        v1 = 0.5
        v2 = max(a1_3, 1.0)
        v3 = max(t2_3, 0.0) if use_tau else 0.0
        f0 = _ob4(v0, v1, v2, v3)
        g: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0) if use_tau else (0.0, 0.0, 0.0)
        free_idx: list[int] = []
        for _ in range(30):
            f0, g, H = _ev4(v0, v1, v2, v3, use_fi=False)
            free_idx = []
            if v0 > 1e-13 or g[0] < 0.0:
                free_idx.append(0)
            if (v1 > 1e-13 or g[1] < 0.0) and (v1 < 1.0 - 1e-13 or g[1] > 0.0):
                free_idx.append(1)
            if v2 > 1.0 + 1e-13 or g[2] < 0.0:
                free_idx.append(2)
            if use_tau and (v3 > 1e-13 or g[3] < 0.0):
                free_idx.append(3)
            if not free_idx or max(abs(g[i]) for i in free_idx) < 1e-12:
                break
            sf = _solve_spd_small(H, g, free_idx)
            if sf is None or sum(g[i] * sv for i, sv in zip(free_idx, sf)) >= 0.0:
                _, _, H_fi = _ev4(v0, v1, v2, v3, use_fi=True)
                sf = _solve_spd_small(H_fi, g, free_idx)
                if sf is None:
                    break
            s0 = s1 = s2 = s3 = 0.0
            for idx_i, sv in zip(free_idx, sf):
                if idx_i == 0:
                    s0 = sv
                elif idx_i == 1:
                    s1 = sv
                elif idx_i == 2:
                    s2 = sv
                else:
                    s3 = sv
            alpha = 1.0
            accepted = False
            while alpha > 1e-8:
                n0 = max(v0 + alpha * s0, 0.0)
                n1 = min(1.0, max(v1 + alpha * s1, 0.0))
                n2 = max(v2 + alpha * s2, 1.0)
                n3 = max(v3 + alpha * s3, 0.0) if use_tau else 0.0
                fn = _ob4(n0, n1, n2, n3)
                if fn <= f0 - 1e-15 or (fn <= f0 + 1e-14 * max(1.0, abs(f0)) and max(abs(n0 - v0), abs(n1 - v1), abs(n2 - v2), abs(n3 - v3)) < 1e-7):
                    v0, v1, v2, v3, f0 = n0, n1, n2, n3, fn
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                break
        x = np.array([v0, v1, v2, v3][:nc_m], dtype=np.float64)
        if free_idx and max(abs(g[i]) for i in free_idx) >= 1e-10:
            from scipy.optimize import minimize
            lb = np.array([0.0, 0.0, 1.0, 0.0][:nc_m], dtype=np.float64)
            ub = np.array([np.inf, 1.0, np.inf, np.inf][:nc_m], dtype=np.float64)
            def _fg_fb(xv: np.ndarray) -> tuple[float, np.ndarray]:
                f_v, g_v, _ = _ev4(float(xv[0]), float(xv[1]), float(xv[2]), float(xv[3]) if use_tau else 0.0, use_fi=True)
                return f_v, np.array(g_v, dtype=np.float64)
            bnds = [(0.0, None), (0.0, 1.0), (1.0, None)] + ([(0.0, None)] if use_tau else [])
            rfb = minimize(_fg_fb, x, jac=True, method="L-BFGS-B", bounds=bnds, options={"maxiter": 80, "ftol": 1e-15, "gtol": 1e-13})
            if np.all(np.isfinite(rfb.x)):
                xc = np.clip(rfb.x, lb, ub)
                fc = _ob4(float(xc[0]), float(xc[1]), float(xc[2]), float(xc[3]) if use_tau else 0.0)
                if fc <= f0:
                    x = xc
                    f0 = fc
        if f3 <= f0:
            out = np.empty(nc_m, dtype=np.float64)
            out[0] = a0_3
            out[1] = 0.0
            out[2] = a1_3
            if use_tau:
                out[3] = t2_3
            return out, f3
        c_f, _ = _cap(float(x[0]))
        out = np.empty(nc_m, dtype=np.float64)
        out[0] = x[0]
        out[1] = x[1] * c_f * x[2]
        out[2] = x[2]
        if use_tau:
            out[3] = x[3]
        return out, f0

    def _solve_no_a0(a1_init: float, t2_init: float, use_tau: bool) -> tuple[float, float, float]:
        # Exact Newton + L-BFGS-B fallback for nested no-mismatch submodel H1: a0 = 0, a_res = 0.
        a1 = max(float(a1_init), 1.0)
        t2 = max(float(t2_init), 0.0) if use_tau else 0.0

        def _ob_n0(v1: float, v2: float) -> float:
            d = v1 * lp + (v2 * lp2 if use_tau else 0.0)
            np.maximum(d, 1e-12, out=d)
            if not robust:
                return float(np.dot(wnp, np.log(d)) + np.dot(wnp_q, 1.0 / d))
            return float(np.dot(wnp, np.log(d) + 4.0 * np.log1p(qp / (c3 * d))))

        def _ev_n0(v1: float, v2: float, use_fi: bool = False):
            d = v1 * lp + (v2 * lp2 if use_tau else 0.0)
            np.maximum(d, 1e-12, out=d)
            inv = 1.0 / d
            inv2 = inv * inv
            if not robust:
                f0 = float(np.dot(wnp, np.log(d)) + np.dot(wnp_q, inv))
                g_w = wnp * inv - wnp_q * inv2
                hw = (wnp * inv2) if use_fi else (wnp * (2.0 * qp * inv - 1.0) * inv2)
            else:
                qd = qp * inv
                inv_den = 1.0 / (c3 + qd)
                f0 = float(np.dot(wnp, np.log(d) + 4.0 * np.log1p(qd / c3)))
                g_w = wnp * inv * (1.0 - 4.0 * qd * inv_den)
                hw = wnp * inv2 * (4.0 * qd * (2.0 * c3 + qd) * (inv_den * inv_den) - 1.0)
                if use_fi:
                    np.maximum(hw, 1e-14, out=hw)
            g1 = float(np.dot(g_w, lp))
            h11 = float(np.dot(hw, lp_sq))
            if use_tau:
                g2 = float(np.dot(g_w, lp2))
                h12 = float(np.dot(hw, lp3))
                h22 = float(np.dot(hw, lp4))
                return f0, (g1, g2), ((h11, h12), (h12, h22))
            return f0, (g1,), ((h11,),)

        f_cur = _ob_n0(a1, t2)
        g_n: tuple[float, ...] = (0.0, 0.0) if use_tau else (0.0,)
        fi_idx: list[int] = []
        for _ in range(25):
            f_cur, g_n, H_n = _ev_n0(a1, t2, use_fi=False)
            fi_idx = []
            if a1 > 1.0 + 1e-13 or g_n[0] < 0.0:
                fi_idx.append(0)
            if use_tau and (t2 > 1e-13 or g_n[1] < 0.0):
                fi_idx.append(1)
            if not fi_idx or max(abs(g_n[i]) for i in fi_idx) < 1e-12:
                break
            sf = _solve_spd_small(H_n, g_n, fi_idx)
            if sf is None or sum(g_n[i] * sv for i, sv in zip(fi_idx, sf)) >= 0.0:
                _, _, H_fi = _ev_n0(a1, t2, use_fi=True)
                sf = _solve_spd_small(H_fi, g_n, fi_idx)
                if sf is None:
                    break
            s1 = s2 = 0.0
            for idx_i, sv in zip(fi_idx, sf):
                if idx_i == 0:
                    s1 = sv
                else:
                    s2 = sv
            alpha = 1.0
            acc = False
            while alpha > 1e-8:
                n1 = max(a1 + alpha * s1, 1.0)
                n2 = max(t2 + alpha * s2, 0.0) if use_tau else 0.0
                fn = _ob_n0(n1, n2)
                if fn <= f_cur - 1e-15 or (fn <= f_cur + 1e-14 * max(1.0, abs(f_cur)) and max(abs(n1 - a1), abs(n2 - t2)) < 1e-7):
                    a1, t2, f_cur = n1, n2, fn
                    acc = True
                    break
                alpha *= 0.5
            if not acc:
                break
        if fi_idx and max(abs(g_n[i]) for i in fi_idx) >= 1e-10:
            from scipy.optimize import minimize
            x_in = np.array([a1, t2] if use_tau else [a1], dtype=np.float64)
            lb_n = np.array([1.0, 0.0] if use_tau else [1.0], dtype=np.float64)
            bnds_n = [(1.0, None), (0.0, None)] if use_tau else [(1.0, None)]

            def _fg_n(xv: np.ndarray) -> tuple[float, np.ndarray]:
                fv, gv, _ = _ev_n0(float(xv[0]), float(xv[1]) if use_tau else 0.0, use_fi=True)
                return fv, np.array(gv, dtype=np.float64)

            rn = minimize(_fg_n, x_in, jac=True, method="L-BFGS-B", bounds=bnds_n, options={"maxiter": 80, "ftol": 1e-15, "gtol": 1e-13})
            if np.all(np.isfinite(rn.x)):
                xc = np.maximum(rn.x, lb_n)
                fc = _ob_n0(float(xc[0]), float(xc[1]) if use_tau else 0.0)
                if fc <= f_cur:
                    a1 = float(xc[0])
                    t2 = float(xc[1]) if use_tau else 0.0
                    f_cur = fc
        return a1, t2, f_cur

    def _solve_base_tau(t2_init: float) -> tuple[float, float]:
        # Exact 1D Newton solver for nested unit-noise baseline H0: a0 = 0, a_res = 0, a1 = 1, tau2 >= 0.
        t2 = max(float(t2_init), 0.0)

        def _ob0(v2: float) -> float:
            d = lp + v2 * lp2
            np.maximum(d, 1e-12, out=d)
            if not robust:
                return float(np.dot(wnp, np.log(d)) + np.dot(wnp_q, 1.0 / d))
            return float(np.dot(wnp, np.log(d) + 4.0 * np.log1p(qp / (c3 * d))))

        f_cur = _ob0(t2)
        for _ in range(25):
            d = lp + t2 * lp2
            np.maximum(d, 1e-12, out=d)
            inv = 1.0 / d
            inv2 = inv * inv
            if not robust:
                g_w = wnp * inv - wnp_q * inv2
                hw = wnp * (2.0 * qp * inv - 1.0) * inv2
            else:
                qd = qp * inv
                inv_den = 1.0 / (c3 + qd)
                g_w = wnp * inv * (1.0 - 4.0 * qd * inv_den)
                hw = wnp * inv2 * (4.0 * qd * (2.0 * c3 + qd) * (inv_den * inv_den) - 1.0)
            g_s = float(np.dot(g_w, lp2))
            if (t2 <= 1e-13 and g_s >= 0.0) or abs(g_s) < 1e-12:
                break
            h_s = float(np.dot(hw, lp4))
            if h_s <= 1e-14:
                h_s = float(np.dot(wnp * inv2, lp4)) if not robust else float(np.dot(np.maximum(hw, 1e-14), lp4))
            if h_s <= 1e-18:
                break
            step = -g_s / h_s
            alpha = 1.0
            acc = False
            while alpha > 1e-8:
                n2 = max(t2 + alpha * step, 0.0)
                fn = _ob0(n2)
                if fn <= f_cur - 1e-15 or (fn <= f_cur + 1e-14 * max(1.0, abs(f_cur)) and abs(n2 - t2) < 1e-7):
                    t2, f_cur = n2, fn
                    acc = True
                    break
                alpha *= 0.5
            if not acc:
                break
        return t2, f_cur

    def _apply_identifiability_shrink(out_v: np.ndarray, f_full: float, use_tau: bool, use_res: bool) -> np.ndarray:
        # Smooth canonical-null Fisher-orthogonal identifiability shrinkage across collinear spectral ridges:
        # - When has_null is True (ker(R) identifies a0, but positive eigenvalues may collapse onto
        #   <= 2 distinct values as on scaled projectors R^2 = c R): weight by the Fisher-orthogonal
        #   effective degrees of freedom evaluated at the canonical null d = lam:
        #     orth_res   = Var_u(res_b / lp) / E_u[(res_b / lp)^2]
        #     orth_tau1  = Var_u(lp2 / lp)   / E_u[(lp2 / lp)^2]
        #     orth_tau1r = Var_u(lp2 / lp | res_b / lp) / E_u[(lp2 / lp)^2]
        #   with exponential shrinkage w = -expm1(-0.5 * w_pos * orth). On scaled projectors (orth = 0)
        #   this smoothly collapses collinear (a_res, tau2) -> 0 without boundary discontinuities; on real
        #   multi-eigenvalue LD (w_pos * orth >> 1), w -> 1 preserving resolvent and polygenic tau2.
        # - When has_null is False (ker(R) carries no mismatch energy): H0 (a0=0, a1=1, tau2>=0) ->
        #   H1 (a0=0, a1>=1, tau2>=0) -> H2 (full), weighted by -expm1(-0.5 * LR).
        if lp.size == 0:
            return out_v
        if has_null:
            a0_f, ar_f, a1_f = float(out_v[0]), float(out_v[1]), float(out_v[2])
            t2_f = float(out_v[3]) if use_tau else 0.0
            w_pos_frac = float(np.sum(wnp))
            if w_pos_frac <= 0.0:
                return out_v
            u = wnp / w_pos_frac
            w_pos = w_tot * w_pos_frac
            inv_lp = 1.0 / np.maximum(lp, 1e-30)
            vr = res_b * inv_lp
            v2 = lp2 * inv_lp
            mr = float(np.dot(u, vr))
            dr = vr - mr
            vr_var = float(np.dot(u, dr * dr))
            er2 = float(np.dot(u, vr * vr))
            orth_res = (vr_var / er2) if er2 > 1e-30 else 0.0
            m2 = float(np.dot(u, v2))
            d2 = v2 - m2
            v2_var = float(np.dot(u, d2 * d2))
            e22 = float(np.dot(u, v2 * v2))
            orth_tau1 = (v2_var / e22) if e22 > 1e-30 else 0.0
            if use_res:
                c_a0, _ = _cap(a0_f)
                if vr_var > 1e-30 and e22 > 1e-30:
                    cov_r2 = float(np.dot(u, dr * d2))
                    v2_cond = max(0.0, v2_var - (cov_r2 * cov_r2) / vr_var)
                    orth_tau1r = v2_cond / e22
                else:
                    orth_tau1r = 0.0
                orth_tau = (1.0 - c_a0) * orth_tau1 + c_a0 * orth_tau1r
            else:
                orth_tau = orth_tau1
            w_res = -math.expm1(-0.5 * w_pos * orth_res) if use_res else 0.0
            w_tau = -math.expm1(-0.5 * w_pos * orth_tau) if use_tau else 0.0
            if (not use_res or w_res >= 1.0) and (not use_tau or w_tau >= 1.0):
                return out_v
            x3_0, _ = _solve_3_mode(False)
            a0_0, a1_0 = float(x3_0[0]), float(x3_0[1])
            if not use_tau:
                res_out = out_v.copy()
                res_out[0] = (1.0 - w_res) * a0_0 + w_res * a0_f
                res_out[1] = w_res * ar_f
                res_out[2] = (1.0 - w_res) * a1_0 + w_res * a1_f
                return res_out
            if use_res and w_res > 0.0:
                out1, _ = _fit_4_mode(False, warm3=x3_0)
                if float(out1[1]) > 0.0:
                    a0_01 = (1.0 - w_res) * a0_0 + w_res * float(out1[0])
                    ar_01 = w_res * float(out1[1])
                    a1_01 = (1.0 - w_res) * a1_0 + w_res * float(out1[2])
                else:
                    a0_01, ar_01, a1_01 = a0_0, 0.0, a1_0
            else:
                a0_01, ar_01, a1_01 = a0_0, 0.0, a1_0
            if use_res:
                x3_t, _ = _solve_3_mode(True)
                th_t = np.array([
                    (1.0 - w_res) * float(x3_t[0]) + w_res * a0_f,
                    w_res * ar_f,
                    (1.0 - w_res) * float(x3_t[1]) + w_res * a1_f,
                    (1.0 - w_res) * float(x3_t[2]) + w_res * t2_f,
                ], dtype=np.float64)
            else:
                th_t = out_v
            res_out = out_v.copy()
            res_out[0] = (1.0 - w_tau) * a0_01 + w_tau * float(th_t[0])
            res_out[1] = (1.0 - w_tau) * ar_01 + w_tau * float(th_t[1])
            res_out[2] = (1.0 - w_tau) * a1_01 + w_tau * float(th_t[2])
            res_out[3] = w_tau * float(th_t[3])
            return res_out
        a0_f, ar_f, a1_f = float(out_v[0]), float(out_v[1]), float(out_v[2])
        t2_f = float(out_v[3]) if use_tau else 0.0
        if a0_f <= 0.0 and (not use_tau or a1_f <= 1.0):
            return out_v
        if a0_f > 0.0:
            a1_1, t2_1, f1 = _solve_no_a0(a1_f, t2_f + a0_f, use_tau)
            if use_tau:
                a1_1b, t2_1b, f1b = _solve_no_a0(a1_f + a0_f, t2_f, True)
                if f1b < f1:
                    a1_1, t2_1, f1 = a1_1b, t2_1b, f1b
            lr_a0 = max(0.0, w_tot * (f1 - f_full))
            wa0 = -math.expm1(-0.5 * lr_a0)
        else:
            a1_1, t2_1, f1 = a1_f, t2_f, f_full
            wa0 = 0.0
        if use_tau and a1_1 > 1.0:
            t2_0, f0 = _solve_base_tau(t2_1 + max(0.0, a1_1 - 1.0))
            lr_a1 = max(0.0, w_tot * (f0 - f1))
            wa1 = -math.expm1(-0.5 * lr_a1)
            a1_01 = (1.0 - wa1) * 1.0 + wa1 * a1_1
            t2_01 = (1.0 - wa1) * t2_0 + wa1 * t2_1
        else:
            a1_01, t2_01 = a1_1, t2_1
        res_out = out_v.copy()
        res_out[0] = wa0 * a0_f
        res_out[1] = wa0 * ar_f
        res_out[2] = (1.0 - wa0) * a1_01 + wa0 * a1_f
        if use_tau:
            res_out[3] = (1.0 - wa0) * t2_01 + wa0 * t2_f
        return res_out

    if not allow_res:
        x3, f3 = _solve_3_mode(allow_tau)
        out = np.empty(4 if allow_tau else 3, dtype=np.float64)
        out[0] = x3[0]
        out[1] = 0.0
        out[2] = x3[1]
        if allow_tau:
            out[3] = x3[2]
        return _apply_identifiability_shrink(out, f3, allow_tau, False)
    if not allow_tau:
        out, f_nt = _fit_4_mode(False)
        return _apply_identifiability_shrink(out, f_nt, False, True)
    out_tau, f_tau = _fit_4_mode(True)
    out_tau = _apply_identifiability_shrink(out_tau, f_tau, True, True)
    if robust or out_tau[3] <= 0.0:
        return out_tau
    # Smooth zero-constant logistic likelihood-ratio weight q_tau = sigmoid(w_tot * (f_notau - f_tau))
    # (not derived from a Self-Liang mixture; exact 0.5 at zero gain, converging to 1 on strong polygenic
    # signal) prevents variational-EM tau2 runaway collapse on sparse multi-signal loci.
    _, f_notau = _fit_4_mode(False, warm3=np.array([out_tau[0], out_tau[2]], dtype=np.float64))
    lr_stat = max(0.0, w_tot * (f_notau - f_tau))
    out_tau[3] = sigmoid(lr_stat) * out_tau[3]
    return out_tau
