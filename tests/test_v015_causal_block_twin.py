"""Full 15-group C++20 vs NumPy twin parity and exact-enumeration check for APSIDAL v0.15.0."""
from __future__ import annotations

import types
import pytest
import apsidal._engine as _eng
import apsidal._native as _nat
import apsidal._reference as ref


@pytest.mark.skipif(not _nat.native_available(), reason="requires native C++20 accelerator")
def test_v015_causal_block_full_15_group_twin_parity() -> None:
    saved = (_eng.SHRINKAGE, _eng.LD_ERROR, _eng.VARIANT_NOISE)
    _eng.finemap = _eng.finemap_engine
    _eng.colocalize = _eng.colocalize_engine
    try:
        globs = {"cb": _eng, "ref": ref, "__name__": "__twin__"}
        exec(_TWIN_BODY, globs)
    finally:
        _eng.SHRINKAGE, _eng.LD_ERROR, _eng.VARIANT_NOISE = saved


_TWIN_BODY = r"""'''Self-checks of the delivered module (two to three minutes on one core): python test_causal_block.py'''

import ctypes, numpy as np, scipy.sparse as sp
from scipy.stats import chi2


def walk(p, n, rho, r):
    X = np.zeros((n, p))
    X[:, 0] = r.standard_normal(n)
    for j in range(1, p):
        X[:, j] = rho * X[:, j - 1] + np.sqrt(1 - rho**2) * r.standard_normal(n)
    return X


def root(R):
    w, v = np.linalg.eigh(R)
    return v * np.sqrt(np.clip(w, 0, None))


def raises(*a, **k):
    try:
        cb.finemap(*a, **k)
    except ValueError:
        return True
    return False


p = 400
X = walk(p, 600, 0.95, np.random.default_rng(0))
R = np.corrcoef(X.T)
L = root(R)
small = np.corrcoef(X[:150].T)
rng = np.random.default_rng(1)
draw = lambda: L @ rng.standard_normal(p)
b3 = np.zeros(p)
b3[[80, 200, 330]] = [8, -9, 7.5]
z = R @ b3 + draw()
same = lambda a, b, q: sorted(sorted(int(q[j]) for j in C) for C in a) == sorted(sorted(C) for C in b)

# 1. order, allele coding and repeat runs change nothing, also when variants are exact copies of each other
a = cb.finemap(z, small)
q = rng.permutation(p)
s = rng.choice([-1.0, 1.0], p)
o = cb.finemap((s * z)[q], (small * np.outer(s, s))[np.ix_(q, q)])
assert np.array_equal(o["pip"], a["pip"][q]) and same(o["cs"], a["cs"], q), "order / sign"
assert np.array_equal(cb.finemap(z, small)["pip"], a["pip"]), "repeat"
d = np.r_[np.arange(p), rng.choice(p, 60), 200, 200]
D = np.round(R[np.ix_(d, d)], 12)
a = cb.finemap(z[d], D)
q = rng.permutation(len(d))
o = cb.finemap(z[d][q], D[np.ix_(q, q)])
assert np.array_equal(o["pip"], a["pip"][q]) and same(o["cs"], a["cs"], q) and np.ptp(a["pip"][d == 200]) == 0, "copies"

# 2. input that is not finite is refused
bad = z.copy()
bad[5] = np.nan
B = R.copy()
B[3, 4] = np.nan
assert raises(bad, R) and raises(z, B) and raises(z, R, n=np.zeros(p)) and raises(z[:-1], R), "input"

# 3. nothing is called without a signal, whatever the panel
for RR in (R, small):
    assert sum(len(cb.finemap(draw(), RR)["cs"]) for _ in range(40)) == 0, "null"

# 4. signals are found and sets are right, exact LD and a 150-person panel
for RR, need in ((R, 0.8), (small, 0.6)):
    hit = tot = good = sets = 0
    for _ in range(30):
        c = rng.choice(np.arange(10, p, 40), 3, replace=False)
        b = np.zeros(p)
        b[c] = rng.choice([-1, 1], 3) * rng.uniform(7, 11, 3)
        cs = cb.finemap(R @ b + draw(), RR)["cs"]
        hit += len(set(c) & set(sum(cs, [])))
        tot += 3
        sets += len(cs)
        good += sum(bool(set(C) & set(c)) for C in cs)
    print(f"recall {hit/tot:.2f}, coverage {good/max(sets, 1):.2f}")
    assert hit / tot >= need and good / max(sets, 1) >= 0.85

# 5. very strong signals stay one signal each
for size in (34, 40, 60, 100, 300):
    b = np.zeros(p)
    b[150] = size
    o = cb.finemap(R @ b + draw(), R)
    assert o["cs"] == [[150]] and o["pip"][150] > 0.95, ("strong", size)
    o = cb.finemap(R @ b + draw(), small)
    assert len(o["cs"]) == 1 and 150 in o["cs"][0], ("strong, small panel", size)

# 6. an isolated 9 or 20 SD outlier under an out-of-sample panel is flagged, not called
for sd in (9.0, 20.0):
    for _ in range(10):
        j = int(rng.integers(20, p - 20))
        y = draw()
        y[j] = sd
        o = cb.finemap(y, small)
        assert not o["cs"] and o["outlier"][j] + o["flip"][j] > 0.5, ("outlier", sd)

# 7. a polygenic background is not reported as signals, whether its size is known or not; flat prior weights change nothing
w = 8 / float((R * R).sum() / p)
y = [R @ rng.normal(0, np.sqrt(w), p) + draw() for _ in range(20)]
assert (
    sum(bool(cb.finemap(x, R, background=w)["cs"]) for x in y) <= 1
), "known background"  # calibrated: at most 3% of such regions
n = sum(bool(cb.finemap(x, R)["cs"]) for x in y)
print("sets under an unknown background:", n, "of 20")
assert n <= 5
big = w
assert np.array_equal(cb.finemap(z, R)["pip"], cb.finemap(z, R, prior_weights=np.full(p, 3.0))["pip"]), "weights"

# 8. dense, sparse and genotype references give the same answer, also around 45 near-copies in a large region
for S in (X, X[:150]):
    D = np.corrcoef(S.T)
    a, g, B = (
        cb.finemap(z, D),
        cb.finemap(z, cb.Genotypes(S)),
        np.where(np.abs(np.subtract.outer(np.arange(p), np.arange(p))) <= 40, D, 0),
    )
    assert np.abs(a["pip"] - g["pip"]).max() < 1e-9 and a["cs"] == g["cs"], "genotypes"
    a, g = cb.finemap(z, B), cb.finemap(z, sp.csr_matrix(B))
    assert np.abs(a["pip"] - g["pip"]).max() < 1e-9 and a["cs"] == g["cs"], "sparse"
r = np.random.default_rng(5)
Y = walk(2500, 400, 0.8, r)
Y[:, 1000:1045] = Y[:, [1000]] + 0.02 * r.standard_normal((400, 45))
D = np.corrcoef(Y.T)
b = np.zeros(2500)
b[[1020, 300, 2000]] = [9, 8, -8]
y = D @ b + ((Y - Y.mean(0)) / Y.std(0) / 20).T @ r.standard_normal(400)
a, g = cb.finemap(y, D), cb.finemap(y, cb.Genotypes(Y))
assert np.abs(a["pip"] - g["pip"]).max() < 1e-9 and a["cs"] == g["cs"], "clique"

# 9. sample sizes: equal sizes change nothing; a causal variant measured in a quarter of the people is still found; several data sets: their order changes nothing, missing variants are allowed
assert np.array_equal(cb.finemap(z, R, n=np.full(p, 5e4))["pip"], cb.finemap(z, R)["pip"]), "equal n"
n = np.full(p, 1e5)
n[200] = 25e3
f = np.sqrt(n / n.max())
b = np.zeros(p)
b[200] = 22
assert 200 in sum(cb.finemap(f * (R @ b), R, n=n)["cs"], []), "small n"
R2 = np.corrcoef(walk(p, 600, 0.8, np.random.default_rng(7)).T)
z2 = R2 @ b3 + root(R2) @ rng.standard_normal(p)
z2[rng.random(p) < 0.2] = np.nan
a, g = cb.finemap([z, z2], [R, R2]), cb.finemap([z2, z], [R2, R])
assert (
    np.array_equal(a["pip"], g["pip"]) and a["cs"] == g["cs"] and np.array_equal(a["pip_by_data"], g["pip_by_data"][::-1])
), "data sets"

# 10. the kernel agrees with the plain NumPy twin at random states
d, i, m = cb._d, cb._i, 50
worst = np.zeros(3)
K_ = cb.library()
A, E, U = cb._f(cb.SHRINKAGE), cb._f(cb.LD_ERROR), cb._f(cb.VARIANT_NOISE)
lap, ln = cb._f(rng.normal(0, 1, (len(A), len(E)))), np.zeros(len(U))
G = cb._Grids(d(A), d(E), d(U), d(lap), d(ln), len(A), len(E), len(U))
M = cb._Model(5.0, 0.01, 100.0, 1e-5, 3)


def probe(z, own, R, g, st, ia, ip, iu, w=0.0, G=G, M=M, vary=None):
    m = len(z)
    Q = cb.Reference(R, m)
    score, mono, unlinked, _ = Q.scan(z)
    blind = mono | unlinked
    one, o = np.ones(m), np.arange(m, dtype=np.int32)
    h, h2 = Q.open(o, o, one), Q.open(o, o, one, square=True) if w else None
    par, vis, link = Q.tree(h, o, one, int(np.argmax(score)))
    zc, own, k = cb._f(z), cb._f(own), blind.astype(np.int8)
    I = cb._Input(h, h2, d(zc), d(own), d(link), i(par), i(vis), k.ctypes.data_as(cb._B), w, 0.01, int(own.max() > 0) if vary is None else int(vary), None)
    out, l = np.zeros(1), np.zeros(m)
    g = np.array([*g, 0], np.int32)
    st = np.array(st, np.int8)
    K_.causal_block_probe(
        ctypes.byref(I), ctypes.byref(G), ctypes.byref(M), i(g), len(g) - 1, st.ctypes.data_as(cb._B), ia, ip, iu, d(out), d(l)
    )
    return out[0], l, (par, vis), blind


for rep in range(60):
    Y = walk(m, int(rng.choice([40, 150, 600])), rng.choice([0.7, 0.95]), np.random.default_rng(100 + rep))
    Rm = np.clip(np.corrcoef(Y.T), -1, 1)
    np.fill_diagonal(Rm, 1)
    K = rep % 5
    g = np.sort(rng.choice(m, K, replace=False))
    y = rng.normal(0, 1, m) + rng.choice([6, 25]) * Rm[:, int(rng.integers(m))]
    own = np.where(rng.random(m) < 0.3, rng.uniform(0, 3, m), 0) * (rep % 3 == 1)
    w = 0.05 * (rep % 4 == 3)
    st = np.zeros(m, int)
    if rep % 2:  # many outliers at once
        st[rng.random(m) < 0.3] = 2
    st[int(rng.integers(m))] = 1
    st[g] = 0
    ia, ip, iu = int(rng.integers(len(A))), int(rng.integers(len(E))), int(rng.choice([0, 0, 1, 4]))
    l0, f, tree, blind = probe(y, own, Rm, g, st, ia, ip, iu, 0.0)
    t = ref.factors(y, Rm, g, tree, blind, st, own, A[ia], U[iu], E, lap[ia], 5.0, 0.01, 100.0, 1e-5, 0.01)
    s_ = ref.state(y, Rm, g, tree, blind, st, own, 100.0)
    Lo = ref.loads(s_, Rm, 5.0)
    l1 = ref.loglik(Lo, A[ia], E[ip], U[iu], 1e-5)
    ok = np.isfinite(t)
    assert np.array_equal(ok, f > -1e299)
    worst[0] = max(worst[0], abs(l0 - l1) / max(1, abs(l1)))
    worst[1] = max(worst[1], (np.abs(f - t)[ok] / np.maximum(1, np.abs(t[ok]))).max())
for rep in range(200):
    n = 1 + rep % 6
    x = rng.normal(0, 8, n)
    x[rng.random(n) < 0.2] = -1e300
    x[0] = 1.5
    e, act = np.zeros(1), np.zeros(n)
    K_.causal_block_subsets(n, d(cb._f(x)), d(e), d(act))
    t = ref.subsets(np.where(x < -1e299, -800, x))
    worst[2] = max(worst[2], abs(e[0] - t[0]), np.abs(act - t[1]).max())
print("largest difference between kernel and twin (log likelihood, log Bayes factor, subsets of data sets):", worst)
assert worst.max() < 1e-6, "twin"

# 11. with exact LD the order in which two signals are added does not matter
ze, tiny = np.zeros(1), np.full(1, 1e-12)
G1 = cb._Grids(d(tiny), d(tiny), d(ze), d(ze), d(ze), 1, 1, 1)
M1 = cb._Model(5.0, 0.0, 100.0, 1e-12, 3)
worst = 0
for rep in range(40):
    k, l = rng.choice(p, 2, replace=False)
    y = R[:, k] * rng.uniform(-6, 6) + R[:, l] * rng.uniform(-6, 6) + draw()
    f = lambda g: probe(y, np.zeros(p), R, g, np.zeros(p, int), 0, 0, 0, G=G1, M=M1)[1]
    a = f([])
    worst = max(worst, abs(a[k] + f([k])[l] - a[l] - f([l])[k]))
print("largest dependence on the order of two signals:", worst)
assert worst < 1e-3, "order of signals"


# 12. evidence of the first 0 .. K signals of a causal set next to a background of unknown size: the twin uses exact eigenvectors
# of the whole region, the kernel one step of subspace iteration, in tiles if the region is large
alive = []  # arrays that the kernel reads


def chain(z, R, model, Kmax, seed=1):
    m = len(z)
    Q = cb.Reference(R, m)
    score, mono, unlinked, _ = Q.scan(z)
    blind = mono | unlinked
    one, o = np.ones(m), np.arange(m, dtype=np.int32)
    h = Q.open(o, o, one)
    par, vis, link = Q.tree(h, o, one, int(np.argmax(score)))
    zc, own, k = cb._f(z), np.zeros(m), blind.astype(np.int8)
    r2 = float((score - 1).sum() / (m * (m - 1)))
    I = cb._Input(h, None, d(zc), d(own), d(link), i(par), i(vis), k.ctypes.data_as(cb._B), -1.0, r2, 0, None)
    g_ = [cb._f(x) for x in (cb.SHRINKAGE, cb.LD_ERROR, cb.VARIANT_NOISE)]
    flat = np.zeros((len(g_[0]), len(g_[1]))), np.zeros(len(g_[2]))
    grids = cb._Grids(*map(d, g_), *map(d, flat), *map(len, g_))
    alive.append((Q, h, one, o, par, vis, link, zc, own, k, g_, flat))
    return cb._V(K_.causal_block_chain(ctypes.byref(I), ctypes.byref(grids), 1, ctypes.byref(model), cb._D(), 0.0, Kmax, seed))


def evidence(z, R, g, post, level):
    c = chain(z, R, M, 12)
    e = np.zeros(len(g) + 1)
    K_.causal_block_evidence(c, 0, d(post), d(level), d(np.zeros(2 * len(z))), i(np.array(g, np.int32)), len(g), d(e))
    K_.causal_block_chain_close(c)
    return e - e[0]


for name, m, rho, n in (("one tile", 250, 0.95, 60), ("tiles", 1200, 0.9, 8)):
    gap = []
    for rep in range(n):
        r = np.random.default_rng(500 + rep)
        n_ = int(r.choice([150, 600, 3000] if m < 1000 else [600, 3000]))
        Y = walk(m, n_, rho, r)
        Rm = np.clip(np.corrcoef(Y.T), -1, 1)
        np.fill_diagonal(Rm, 1)
        g = np.sort(r.choice(m, 4, replace=False))
        b = r.normal(0, np.sqrt(r.choice([0, 2, 10]) * m / (Rm**2).sum()), m)
        b[g[: rep % 4]] += r.choice([-1, 1], rep % 4) * r.uniform(6, 30, rep % 4)
        y = Rm @ b + root(Rm) @ r.standard_normal(m)
        post = r.dirichlet(np.full(len(E), 0.1)) * (E * (y**2).max() < 3)  # levels that this region could have
        post /= post.sum()
        level = np.array([r.choice([0, 0.01]), 0, r.choice([0, 0.05]), 0])
        a = evidence(y, Rm, g, post, level)
        e = ref.evidence(y, Rm, g, post, level[0], level[2], E, phi=level[1])
        gap.append((np.abs(a - e + e[0]) / (5 + np.abs(e - e[0]))).max())
    print(f"evidence of causal sets, |kernel - twin| / (5 + |twin|) ({name}): median, largest", np.quantile(gap, [0.5, 1]))
    assert np.median(gap) < 0.1 and max(gap) < (0.15 if m < 1000 else 0.4), "background"

# 13. without LD error everything can be checked against enumeration in a region of 6 variants (every causal set of at most two, every
# variant clean, flipped or an outlier): the log density of every state is exact, and states drawn from the exact posterior keep its
# distribution after some sweeps (this holds only if every step of the sampler is right, however slowly it moves)
levels = cb.SHRINKAGE, cb.LD_ERROR, cb.VARIANT_NOISE
cb.SHRINKAGE, cb.LD_ERROR, cb.VARIANT_NOISE = np.array([1e-12]), np.array([1e-12]), np.array([0, 1e-12])
wide = cb._Model(5.0, 0.0, 400.0, 1e-12, 3)  # effects up to 20 are within the prior


def visit(c, state, sweeps):
    (g, st), n, h = state, np.array([len(state[0])], np.int32), np.zeros(8, np.int32)
    h[: len(g)] = g
    st = np.array(st, np.int8)
    l = K_.causal_block_state(c, sweeps, i(n), i(h), st.ctypes.data_as(cb._B))
    return l, (tuple(sorted(h[: n[0]].tolist())), tuple(st.tolist()))


worst, chance = 0, []
for rep in (4, 8, 14, 17, 69, 40):
    r, m = np.random.default_rng(100 + rep), 6
    rho, o, sg = float(r.choice([0.5, 0.8, 0.9])), r.permutation(m), r.choice([-1.0, 1.0], m)
    Rm = rho ** np.abs(np.subtract.outer(np.arange(m), np.arange(m)))[np.ix_(o, o)] * np.outer(sg, sg)
    b = np.zeros(m)
    b[r.choice(m, rep % 3, replace=False)] = r.choice([-1, 1], rep % 3) * r.uniform(3, 6, rep % 3)
    y = Rm @ b + np.linalg.cholesky(Rm) @ r.standard_normal(m)
    if rep % 2:
        y[int(r.integers(m))] *= -1
    if rep % 5 == 4:
        y[int(r.integers(m))] += 5
    exact = ref.enumerate_all(y, Rm, 400.0)
    states, l = list(exact), np.array(list(exact.values()))
    prob = np.exp(l - ref.logsum(l))
    c = chain(y, Rm, wide, 2)
    effect = lambda g, st: np.abs(np.linalg.solve(Rm[np.ix_(g, g)], np.where(np.array(st) == 1, -y, y)[list(g)])).max(initial=0)
    e = np.array([visit(c, x, 0)[0] - v for x, v in exact.items() if effect(*x) <= 20])
    worst = max(worst, np.abs(e - np.median(e)).max())
    seen, place, draws = np.zeros(len(states)), {x: k for k, x in enumerate(states)}, 20000
    for x in r.choice(len(states), draws, p=prob):
        seen[place[visit(c, states[x], 3)[1]]] += 1
    big = draws * prob >= 5
    a, e = np.r_[seen[big], seen[~big].sum()], draws * np.r_[prob[big], prob[~big].sum()]
    chance.append(float(chi2.sf(((a - e) ** 2 / e).sum(), len(e) - 1)))
    K_.causal_block_chain_close(c)
print(f"log density of a state against enumeration: {worst:.1e}; chi-square test of the sampler, p-values:", np.round(chance, 3))
assert worst < 1e-5 and min(chance) > 1e-4, "exact posterior"

# 14. chains are independent, also if their seeds differ by a multiple of the step of the random number generator
paths = []
for seed in (1, (1 + 1000 * 0x9E3779B97F4A7C15) % 2**64):
    c, x, path = chain(y, Rm, wide, 2, seed), ((), (0,) * m), []
    for _ in range(4000):
        x = visit(c, x, 1)[1]
        path.append(hash(x))
    paths.append(np.array(path))
    K_.causal_block_chain_close(c)
same = max(np.mean(paths[0][3000 + s : 3500 + s] == paths[1][3000:3500]) for s in range(-500, 500))
print(f"two chains are in the same state in at most {same:.2f} of the sweeps, whatever the shift between them")
assert same < 0.8, "independent chains"

# 15. several data sets: the sampler against the exact posterior by enumeration, also with prior weights and with variants, causal
# ones among them, that a data set did not measure
off = []
for rep in range(8):
    r, m = np.random.default_rng(700 + rep), 6
    g, Zs, Rs = r.choice(m, 1 + rep % 2, replace=False), [], []
    for _ in range(2):
        rho, o, sg = float(r.choice([0.5, 0.8, 0.9])), r.permutation(m), r.choice([-1.0, 1.0], m)
        Rm = rho ** np.abs(np.subtract.outer(np.arange(m), np.arange(m)))[np.ix_(o, o)] * np.outer(sg, sg)
        b = np.zeros(m)
        b[g] = 4 + rep % 2
        Rs.append(Rm)
        Zs.append(Rm @ b + np.linalg.cholesky(Rm) @ r.standard_normal(m))
    w = np.exp(r.standard_normal(m)) if rep in (2, 3) else None
    if rep >= 4:
        Zs[1][g[0]] = Zs[0][(g[0] + 1) % m] = np.nan
    pip, act, K = ref.enumerate_several(Zs, Rs, 400.0, w)
    o = cb.finemap(Zs, Rs, background=0, prior_weights=w, v=400.0, states=1, eps=1e-12, pu=0, Kmax=2, block=10000, max_rounds=2)
    off.append(max(np.abs(o["pip"] - pip).max(), np.abs(o["pip_by_data"] - act).max(), np.abs(o["K"][:3] - K).max()))
print("two data sets, largest difference to the exact posterior in every region:", np.round(off, 3))
assert max(off[::2]) < 0.05 and max(off) < 0.2, "several data sets"

# 16. nested uneven-n (vary=2 / nest=True) exact C++ edges_shared() vs _reference.py parity for K >= 1, a > 0, nug > 0
m_n = 12
Rn = 0.85 ** np.abs(np.subtract.outer(np.arange(m_n), np.arange(m_n)))
rn = np.random.default_rng(1601)
b_n = np.zeros(m_n); b_n[3] = 7.0; b_n[8] = -5.5
yn = Rn @ b_n + np.linalg.cholesky(Rn) @ rn.standard_normal(m_n)
own_n = np.array([0.0] * 6 + [4.0] * 6)
st_n = np.zeros(m_n, np.int8)
for g_n, ia_n, ip_n, iu_n in [([], 0, 0, 0), ([3], 4, 2, 0), ([3], 4, 2, 2), ([3, 8], 4, 2, 2)]:
    l0_n, f_n, tree_n, blind_n = probe(yn, own_n, Rn, g_n, st_n, ia_n, ip_n, iu_n, 0.0, vary=2)
    s_n = ref.state(yn, Rn, g_n, tree_n, blind_n, st_n, own_n, 100.0, nest=True)
    Lo_n = ref.loads(s_n, Rn, 5.0)
    ref_ll = ref.loglik(Lo_n, A[ia_n], E[ip_n], U[iu_n], 1e-5)
    assert abs(float(l0_n) - float(ref_ll)) < 1e-12, f"nest=True C++ vs ref parity failed for g={g_n}: {l0_n} vs {ref_ll}"
# 16b. nested uneven-n near-duplicate parent (0 < h[k] < 1e-4 while h[k]+xx[k] >= 1e-4): exact C++ edges() vs _reference.py
for h1_t in (2e-4, 1.01e-4, 9.9e-5, 5e-5, 1e-5, 1e-6):
    r01 = float(np.sqrt(max(1.0 - h1_t, 0.0)))
    Rp = np.eye(8)
    Rp[0, 1] = Rp[1, 0] = r01
    Rp[1, 2] = Rp[2, 1] = 0.85
    Rp[0, 2] = Rp[2, 0] = r01 * 0.85
    for j_p in range(3, 8):
        Rp[j_p - 1, j_p] = Rp[j_p, j_p - 1] = 0.4
    wp, Vp = np.linalg.eigh(Rp)
    Rp = (Vp * np.maximum(wp, 1e-9)) @ Vp.T
    di = 1.0 / np.sqrt(np.diag(Rp))
    Rp = Rp * np.outer(di, di)
    Rp[0, 1] = Rp[1, 0] = r01
    np.fill_diagonal(Rp, 1.0)
    zp = np.array([6.0, 5.95, 5.1, 0.8, -0.4, 0.3, -0.7, 0.2])
    own_p = np.array([0.0, 0.5, 0.5, 0.2, 0.2, 0.2, 0.2, 0.2])
    st_p = np.zeros(8, np.int8)
    l0_p, f_p, tr_p, bl_p = probe(zp, own_p, Rp, [0], st_p, 4, 2, 2, 0.0, vary=2)
    s_p = ref.state(zp, Rp, [0], tr_p, bl_p, st_p, own_p, 100.0, nest=True)
    Lo_p = ref.loads(s_p, Rp, 5.0)
    ref_ll_p = ref.loglik(Lo_p, A[4], E[2], U[2], 1e-5)
    assert abs(float(l0_p) - float(ref_ll_p)) < 1e-12, f"nest near-dup h1={h1_t}: |dLL|={abs(float(l0_p)-float(ref_ll_p)):.3e}"
    ref_f_p = ref.factors(zp, Rp, [0], tr_p, bl_p, st_p, own_p, A[4], U[2], E, lap[4], 5.0, 0.01, 100.0, 1e-5, 0.0, nest=True)
    fin_p = np.isfinite(ref_f_p) & np.isfinite(f_p)
    assert float(np.max(np.abs(f_p[fin_p] - ref_f_p[fin_p]))) < 1e-7, f"nest near-dup h1={h1_t}: max|dLBF|={np.max(np.abs(f_p[fin_p]-ref_f_p[fin_p])):.3e}"
print("Group 16 (nest=True K>=1 a>0 nug>0 + near-dup h[k]<1e-4 C++ vs _reference.py) passed to < 1e-12")
cb.SHRINKAGE, cb.LD_ERROR, cb.VARIANT_NOISE = levels
print("all checks passed")
"""
