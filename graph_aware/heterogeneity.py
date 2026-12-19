"""Within-cell heterogeneity of the age effect, from edge-level slopes.

For every edge e, the model-free referee of graph_aware.permutation.change_z is
fitted to the edge itself: change scores (every child seen exactly twice) or
within-child OLS (otherwise), on the design columns that vary within child,
giving an edge slope beta_e for age. Per cell c, three statistics:

  mean    z of the cell-average slope, mean_e beta_e. This is exactly change_z
          on the cell mean (the slope is linear in Y), with HC1 / CR1 SEs,
          so the usual normal p-value applies.
  spread  Q_c = sample variance of beta_e over the cell's edges. With one
          common age effect in the cell it only measures noise; edges with
          different age effects make it larger.
  any     the mean and spread p-values combined by the Cauchy combination
          (ACAT; valid under dependence between the two): small if the
          cell's edges change with age in any way, a common shift, opposite
          signs, or a subset of edges.

Null distributions come from the permutation of graph_aware.permutation
(ages shuffled within child, trajectories between children within strata).
The edge noise and its correlation across edges are kept, so nothing about
V_c has to be modeled. For `spread` the permutation null is also valid when
the cell has a common nonzero age effect: under a permutation that effect adds
the same amount to every edge's slope and drops out of the variance.

p-values. With B permutations an empirical p-value cannot fall below
1 / (B + 1), too coarse for BH over 120 cells, so spread gets a scaled
chi-square approximation a * chi2_nu with mean and variance matched to the
permutation null of that cell (Satterthwaite); the empirical p is reported
too. Calibration is checked on the permutations themselves (leave-one-out),
reported as null rejection rates. (A SKAT-like mean_e z_e^2 was tried as the
`any` statistic: its null has a heavy chi2_1 component from the shared shift,
and moment approximations were anticonservative in the tail.)

Heterogeneity in slope units: tau_c^2 = Q_obs - mean(Q_null), the variance of
the true edge slopes in the cell (truncated at 0). With a normal spread of
edge effects, Phi(|mean slope| / tau) is the share of edges whose true slope
has the sign of the cell average.
"""
import time
import warnings

import numpy as np
from scipy import sparse, stats

from .inference import adjust_pvalues
from .models import build_design_matrix
from .permutation import _visits_by_count, perm_rng, permute_age

STATS = ("mean", "spread", "any")
_PERM = ("mean", "spread")            # computed per permutation; any combines them


# ── design: change scores or within-child ────────────────────────────────

class _Within:
    """How Y and X are transformed (fixed for all permutations), and the SE type."""

    def __init__(self, subject_id, wave):
        groups = _visits_by_count(subject_id, wave)
        if set(groups) == {2}:
            _, rows = groups[2]
            self.kind, self.r0, self.r1 = "change", rows[:, 0], rows[:, 1]
            self.n, self.ind = len(rows), None
        else:
            self.kind = "within"
            self.mask = np.bincount(subject_id)[subject_id] >= 2
            sid = subject_id[self.mask]
            self.g = np.unique(sid, return_inverse=True)[1]
            self.ng, self.n = int(self.g.max()) + 1, len(sid)
            self.cnt = np.bincount(self.g)
            self.ind = sparse.csr_matrix((np.ones(self.n), (self.g, np.arange(self.n))),
                                         shape=(self.ng, self.n))

    def apply(self, A):
        A = np.asarray(A, dtype=np.float64)
        if self.kind == "change":
            return A[self.r1] - A[self.r0]
        A = A[self.mask]
        means = (self.ind @ A) / self.cnt[:, None]
        return A - means[self.g]

    def projector(self, X, focus_col):
        """(P, a, k): slopes = P @ dY (k x E); a = row of P for the focus column."""
        D = self.apply(X)
        scale = np.maximum(np.abs(X).max(axis=0), 1e-300)
        varies = np.abs(D).max(axis=0) > 1e-10 * scale
        if not varies[focus_col]:
            raise ValueError("the focus column does not vary within child")
        j = int(np.flatnonzero(varies).tolist().index(focus_col))
        D = D[:, varies]
        P = np.linalg.pinv(D.T @ D) @ D.T                 # (k, n)
        return D, P, j

    def se2(self, a, R, k):
        """Squared SE of a' dY for every column of the residuals R (n x m)."""
        n = self.n
        if self.kind == "change":                         # HC1
            return (a ** 2) @ (R ** 2) * n / (n - k)
        S = self.ind @ (a[:, None] * R)                   # CR1, clustered by child
        ng = self.ng
        return (S ** 2).sum(axis=0) * ng / (ng - 1) * (n - 1) / (n - k)


# ── per-chunk statistics for all permutations ────────────────────────────

def _chunks(edges_per_cell, chunk_edges):
    out, cur, size = [], [], 0
    for c, e in enumerate(edges_per_cell):
        cur.append(c); size += len(e)
        if size >= chunk_edges:
            out.append(cur); cur, size = [], 0
    if cur:
        out.append(cur)
    return out


def _chunk_stats(dY, offsets, sizes, projs, wt, edge_out=None):
    """
    dY (n, m) transformed edges of a group of whole cells (contiguous by cell),
    offsets: start of each cell's columns. projs: list of (D, P, j) per
    permutation. Returns {stat: (B+1, n_cells)} and fills edge_out (b = 0).
    """
    nb, ncell = len(projs), len(sizes)
    res = {s: np.empty((nb, ncell)) for s in _PERM}
    res["slope"] = np.empty((nb, ncell))
    for b, (D, P, j) in enumerate(projs):
        M = P @ dY                                         # (k, m)
        R = dY - D @ M
        k = D.shape[1]
        a = P[j]
        beta = M[j]
        z = beta / np.sqrt(wt.se2(a, R, k))
        sb = np.add.reduceat(beta, offsets)
        sb2 = np.add.reduceat(beta ** 2, offsets)
        mean_b = sb / sizes
        with np.errstate(invalid="ignore", divide="ignore"):
            q = (sb2 - sizes * mean_b ** 2) / (sizes - 1)
        q[sizes < 2] = np.nan
        Rbar = np.add.reduceat(R, offsets, axis=1) / sizes[None, :]
        res["slope"][b] = mean_b
        res["mean"][b] = mean_b / np.sqrt(wt.se2(a, Rbar, k))
        res["spread"][b] = q
        if b == 0 and edge_out is not None:
            edge_out["slope"].append(beta)
            edge_out["z"].append(z)
    return res


def _fmt(s):
    s = float(s)
    return f"{s:.0f}s" if s < 60 else (f"{int(s // 60)}m{int(s % 60):02d}s" if s < 3600
                                       else f"{int(s // 3600)}h{int(s % 3600 // 60):02d}m")


def permutation_stats(Y, age, extra, extra_cols, interactions, subject_id, wave, edges_per_cell,
                      B=200, seed=0, strata=None, chunk_edges=4000, focus="age", verbose=True):
    """
    Y (N_obs, E), may be a memmap (read one group of cells at a time).
    Returns (stats, edges): stats = {name: (B+1, C)} for slope, mean, spread
    (row 0 = observed); edges = {"slope", "z"} (E,) in Y's column order;
    plus "kind" ("change" or "within") in stats["kind"].
    """
    subject_id, wave = np.asarray(subject_id), np.asarray(wave)
    wt = _Within(subject_id, wave)
    cache = _visits_by_count(subject_id, wave)
    projs = []
    for b in range(B + 1):
        a = age if b == 0 else permute_age(age, subject_id, wave, perm_rng(seed, b), strata, _cache=cache)
        X, names = build_design_matrix(a, extra, extra_cols, interactions)
        projs.append(wt.projector(X, names.index(focus)))

    C, E = len(edges_per_cell), Y.shape[1]
    out = {s: np.full((B + 1, C), np.nan) for s in _PERM + ("slope",)}
    e_slope, e_z = np.full(E, np.nan), np.full(E, np.nan)
    groups = _chunks(edges_per_cell, chunk_edges)
    t0 = time.time()
    for i, cells in enumerate(groups, 1):
        cols = np.concatenate([edges_per_cell[c] for c in cells])
        sizes = np.array([len(edges_per_cell[c]) for c in cells], dtype=float)
        offsets = np.r_[0, np.cumsum(sizes)[:-1]].astype(int)
        srt = np.argsort(cols)                               # read columns in file order
        dY = np.empty((wt.n, len(cols)))
        dY[:, srt] = wt.apply(np.asarray(Y[:, cols[srt]], dtype=np.float64))
        eo = {"slope": [], "z": []}
        r = _chunk_stats(dY, offsets, sizes, projs, wt, eo)
        for s in out:
            out[s][:, cells] = r[s]
        e_slope[cols], e_z[cols] = eo["slope"][0], eo["z"][0]
        if verbose:
            el = time.time() - t0
            done = sum(len(edges_per_cell[c]) for g in groups[:i] for c in g)
            print(f"  [{i}/{len(groups)}] cells {cells[0]}-{cells[-1]} ({int(sizes.sum())} edges, "
                  f"{B} perms) | elapsed {_fmt(el)}, ETA {_fmt(el / done * (E - done))}", flush=True)
    out["kind"] = wt.kind
    return out, {"slope": e_slope, "z": e_z}


# ── p-values, tau, summary ───────────────────────────────────────────────

def _scaled_chi2_p(t, m, v):
    """P(a chi2_nu >= t) with a nu = m, 2 a^2 nu = v."""
    with np.errstate(invalid="ignore", divide="ignore"):
        a = v / (2 * m)
        nu = 2 * m ** 2 / v
        return stats.chi2.sf(t / a, nu)


def cauchy_combine(p1, p2):
    """ACAT p-value of two p-values with equal weights."""
    p1, p2 = np.clip(p1, 1e-300, 1 - 1e-16), np.clip(p2, 1e-300, 1 - 1e-16)
    t = 0.5 * np.tan((0.5 - p1) * np.pi) + 0.5 * np.tan((0.5 - p2) * np.pi)
    return 0.5 - np.arctan(t) / np.pi


def summarize(st, method="BH", alpha=0.05):
    """
    st from permutation_stats. Returns (per-cell dict of arrays, summary dict).
    Null rejection rates: for every permutation b, its p-values computed
    against the other permutations (leave-one-out), share of cells with
    p < alpha, averaged over b. Should be about alpha.
    """
    obs_s, obs_z, Q = st["slope"][0], st["mean"][0], st["spread"][0]
    Nz, NQ = st["mean"][1:], st["spread"][1:]
    B = Nz.shape[0]
    pm = lambda z: 2 * stats.norm.sf(np.abs(z))
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # one-edge cells: no spread
        m, v = np.nanmean(NQ, axis=0), np.nanvar(NQ, axis=0, ddof=1)
    cell = {"mean_slope": obs_s, "z_mean": obs_z, "p_mean": pm(obs_z),
            "spread_obs": Q, "spread_null_mean": m, "p_spread": _scaled_chi2_p(Q, m, v),
            "p_spread_perm": (1 + (NQ >= Q[None, :]).sum(axis=0)) / (B + 1)}
    cell["p_any"] = cauchy_combine(cell["p_mean"], cell["p_spread"])
    # leave-one-out calibration on the permutations
    S1, S2 = np.nansum(NQ, axis=0), np.nansum(NQ ** 2, axis=0)
    m_l = (S1[None, :] - NQ) / (B - 1)
    v_l = ((S2[None, :] - NQ ** 2) - (B - 1) * m_l ** 2) / (B - 2)
    pq = _scaled_chi2_p(NQ, m_l, v_l)
    null_p = {"mean": pm(Nz), "spread": pq, "any": cauchy_combine(pm(Nz), pq)}
    calib = {s: float(np.nanmean(null_p[s] < alpha)) for s in STATS}

    tau2 = np.maximum(Q - m, 0.0)
    cell["tau"] = np.sqrt(tau2)
    with np.errstate(invalid="ignore", divide="ignore"):
        cell["tau_over_mean"] = cell["tau"] / np.abs(obs_s)
        cell["share_same_sign"] = np.where(tau2 > 0, stats.norm.cdf(np.abs(obs_s) / cell["tau"]), 1.0)
    cell["share_same_sign"][~np.isfinite(Q)] = np.nan
    for s in STATS:
        p = cell[f"p_{s}"]
        ok = np.isfinite(p)
        sig = np.zeros(p.shape, bool)
        if ok.any():
            sig[ok] = adjust_pvalues(p[ok], method) < alpha
        cell[f"sig_{s}"] = sig
    sm = cell["sig_mean"]
    summary = {"kind": st.get("kind"), "n_perm": B,
               **{f"sig_{s}": int(cell[f"sig_{s}"].sum()) for s in STATS},
               "any_not_mean": int((cell["sig_any"] & ~sm).sum()),
               "mean_not_any": int((sm & ~cell["sig_any"]).sum()),
               **{f"null_reject_{s}": calib[s] for s in STATS},
               "median_tau_over_mean_sig_mean": float(np.nanmedian(cell["tau_over_mean"][sm])) if sm.any() else np.nan,
               "median_share_same_sign_sig_mean": float(np.nanmedian(cell["share_same_sign"][sm])) if sm.any() else np.nan}
    return cell, summary
