"""Regression tests for LD-cache byte accounting when threads share one LD matrix."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest
import scipy.sparse as sp

import apsidal
from apsidal import _spectral

N_THREADS = 4


@pytest.fixture(autouse=True)
def _fresh_cache():
    _spectral.clear_ld_cache()
    yield
    _spectral.clear_ld_cache()


def _panel(seed: int, p: int = 40, n_ref: int = 120) -> np.ndarray:
    X = np.random.default_rng(seed).standard_normal((n_ref, p))
    X[:, 1:] += 0.8 * X[:, :-1]
    X -= X.mean(axis=0)
    return X / np.sqrt(np.mean(X * X, axis=0))


def _finemap_concurrently(monkeypatch: pytest.MonkeyPatch, ld) -> list[np.ndarray]:
    """Fine-map N_THREADS traits on one LD matrix, with every thread missing the cache."""
    barrier = Barrier(N_THREADS, timeout=30)
    cache_put = _spectral._cache_put

    def put_together(key, spec):
        barrier.wait()
        cache_put(key, spec)

    zs = np.random.default_rng(7).standard_normal((N_THREADS, ld.shape[0]))
    zs[:, 5] += 8.0
    with monkeypatch.context() as patch, ThreadPoolExecutor(N_THREADS) as pool:
        patch.setattr(_spectral, "_cache_put", put_together)
        pips = list(pool.map(lambda _: apsidal.prepare_spectral_ld(ld).lam, zs))
    for z, pip in zip(zs, pips):
        np.testing.assert_array_equal(pip, apsidal.prepare_spectral_ld(ld).lam)
    return pips


@pytest.mark.parametrize("kind", ["dense", "factored", "sparse"])
def test_concurrent_misses_count_each_cached_entry_once(monkeypatch, kind):
    X = _panel(0)
    R = X.T @ X / X.shape[0]
    ld = {"dense": R, "factored": apsidal.FactoredLD(X), "sparse": sp.csr_matrix(R)}[kind]
    _finemap_concurrently(monkeypatch, ld)
    assert len(_spectral._EIGH_CACHE) == 1
    assert _spectral._EIGH_CACHE_BYTES == sum(size for size, _ in _spectral._EIGH_CACHE.values())


def test_loci_that_fit_the_budget_stay_cached_after_concurrent_misses(monkeypatch):
    panels = [_panel(seed) for seed in range(3)]
    loci = [X.T @ X / X.shape[0] for X in panels]
    apsidal.prepare_spectral_ld(loci[0])
    monkeypatch.setattr(_spectral, "_EIGH_CACHE_MAX_BYTES", 3 * _spectral._EIGH_CACHE_BYTES)
    _spectral.clear_ld_cache()

    _finemap_concurrently(monkeypatch, loci[0])
    first_pass = [apsidal.prepare_spectral_ld(R) for R in loci]
    second_pass = [apsidal.prepare_spectral_ld(R) for R in loci]
    assert all(a is b for a, b in zip(first_pass, second_pass))
