"""Permutation null for the age effect, for any number of waves.

Under the null of no age effect, a child's visits are exchangeable, and so are
children with the same number of visits. One permutation therefore

  1. shuffles each child's ages among the child's own visits (breaks the
     within-child age-brain link, the main source of information), then
  2. gives each child the shuffled age trajectory of another child with the
     same number of visits, within a stratum such as site (breaks the
     between-child link).

Shuffling between children alone is NOT a null: every child's age still rises
between visits, so the longitudinal effect survives it. The brain data and all
other covariates stay with their own observation; interactions with age are
rebuilt from the permuted age. (No age effect also means no other systematic
change between visits: the models have no wave term.) With covariates this is
the simple permutation of age; Freedman-Lane is not implemented.

A second scheme, permute_between, shuffles a child-level value (for example
person-mean age) between children with the same number of visits in the same
stratum, keeping everything else, including each child's deviations from
their mean age. It is the null for "no between-child age effect" (the
age_between slope in the split form). It is NOT a null for the Mundlak
contextual effect (between slope = within slope): with a within-child age
effect, shuffled person means have between slope 0, so their contextual
effect is minus the within slope.

Fast methods, all on cell means (Ybar):
  lmm     cell-averaged LMM with a subject random intercept (graph_aware.lmm)
  change  model-free referee. Every child seen exactly twice: change scores,
          OLS of the change in each cell mean on the change of every column of
          the design that varies within child (no intercept), HC1 SEs.
          Otherwise: within-child (fixed-effects) OLS, SEs clustered by child.
"""
import numpy as np

from .inference import adjust_pvalues, z_to_pvals
from .lmm import build_exog, fit_all_cells
from .models import build_design_matrix

# ── the permutation ──────────────────────────────────────────────────────


def _visits_by_count(subject_id, wave):
    """{T: (n_children_T, T) array of observation indices, each row in wave order},
    plus the child ids in the same row order."""
    order = np.lexsort((wave, subject_id))
    sid = subject_id[order]
    M = int(subject_id.max()) + 1
    T_of = np.bincount(subject_id, minlength=M)
    starts = np.r_[0, np.cumsum(T_of)[:-1]]
    out = {}
    for T in np.unique(T_of[T_of > 0]):
        kids = np.flatnonzero(T_of == T)
        rows = order[(starts[kids][:, None] + np.arange(T)[None, :])]
        assert (sid[starts[kids]] == kids).all()
        out[int(T)] = (kids, rows)
    return out


def permute_age(age, subject_id, wave, rng, strata=None, _cache=None):
    """
    age        (N_obs,) the age covariate (any centering; values are only reassigned)
    subject_id (N_obs,) int 0..M-1;  wave (N_obs,) int
    strata     (M,) label per child for the between-child shuffle (e.g. site);
               None = all children exchangeable
    Returns the permuted (N_obs,) age.
    """
    age = np.asarray(age, dtype=np.float64)
    groups = _cache if _cache is not None else _visits_by_count(subject_id, wave)
    out = np.empty_like(age)
    for T, (kids, rows) in groups.items():
        A = rng.permuted(age[rows], axis=1)              # 1. within child
        lab = np.zeros(len(kids), int) if strata is None else np.asarray(strata)[kids]
        src = np.arange(len(kids))
        for s in np.unique(lab):                         # 2. between children, same T and stratum
            idx = np.flatnonzero(lab == s)
            src[idx] = rng.permutation(idx)
        out[rows] = A[src]
    return out


def perm_rng(seed, b):
    """Independent, reproducible stream for permutation b (b = 0: observed data)."""
    return np.random.default_rng([int(seed), int(b)])


def permute_between(values, subject_id, wave, rng, strata=None, _cache=None):
    """
    values (N_obs,) constant within child (e.g. person-mean age). Each child
    gets the value of another child with the same number of visits in the same
    stratum. Returns (N_obs,).
    """
    values = np.asarray(values, dtype=np.float64)
    groups = _cache if _cache is not None else _visits_by_count(subject_id, wave)
    out = np.empty_like(values)
    for T, (kids, rows) in groups.items():
        v = values[rows[:, 0]]
        if not np.allclose(values[rows], v[:, None]):
            raise ValueError("permute_between: values vary within child")
        lab = np.zeros(len(kids), int) if strata is None else np.asarray(strata)[kids]
        src = np.arange(len(kids))
        for s in np.unique(lab):
            idx = np.flatnonzero(lab == s)
            src[idx] = rng.permutation(idx)
        out[rows] = v[src][:, None]
    return out


# ── fast methods ─────────────────────────────────────────────────────────


def lmm_z(Ybar, exog, groups, focus_col=1, strict=False):
    """(C,) Wald z of column `focus_col` from the cell-averaged LMM."""
    est, se, _ = fit_all_cells(Ybar, exog, groups, strict=strict, verbose=False)
    return est[:, focus_col] / se[:, focus_col]


def change_z(Ybar, X, subject_id, wave, focus_col=1):
    """
    (C,) z of design column `focus_col` from the model-free referee.
    Columns that do not vary within child (intercept, time-invariant
    covariates, site) drop out. Returns (z, kind) with kind "change" or "within".
    """
    groups = _visits_by_count(subject_id, wave)
    if set(groups) == {2}:
        _, rows = groups[2]
        D = X[rows[:, 1]] - X[rows[:, 0]]
        dY = Ybar[rows[:, 1]] - Ybar[rows[:, 0]]
        clusters, kind = None, "change"
    else:
        mask = np.bincount(subject_id)[subject_id] >= 2     # children seen once carry no within information
        sid = subject_id[mask]
        cnt = np.bincount(sid)
        def demean(A):
            s = np.zeros((cnt.size,) + A.shape[1:])
            np.add.at(s, sid, A)
            return A - (s / np.maximum(cnt, 1)[:, None])[sid]
        D, dY = demean(X[mask]), demean(Ybar[mask])
        clusters, kind = sid, "within"

    scale = np.maximum(np.abs(X).max(axis=0), 1e-300)
    varies = np.abs(D).max(axis=0) > 1e-10 * scale
    if not varies[focus_col]:
        raise ValueError("the focus column does not vary within child")
    j = int(np.flatnonzero(varies).tolist().index(focus_col))
    D = D[:, varies]
    n, k = D.shape
    G = np.linalg.pinv(D.T @ D)
    beta = G @ (D.T @ dY)                           # (k, C)
    E = dY - D @ beta                               # (n, C)
    a = D @ G[:, j]                                 # (n,): beta_j = a' dY
    if clusters is None:                            # HC1
        var = (a ** 2) @ (E ** 2) * n / (n - k)
    else:                                           # CR1, clustered by child
        g = np.unique(clusters, return_inverse=True)[1]
        ng = g.max() + 1
        S = np.zeros((ng, E.shape[1]))
        np.add.at(S, g, a[:, None] * E)
        var = (S ** 2).sum(axis=0) * ng / (ng - 1) * (n - 1) / (n - k)
    return beta[j] / np.sqrt(var), kind


def sig_count(z, method="BH", alpha=0.05):
    """Number of cells significant after correction over the cells (non-finite z ignored)."""
    z = np.asarray(z, dtype=float)
    ok = np.isfinite(z)
    if not ok.any():
        return 0
    return int((adjust_pvalues(z_to_pvals(z[ok]), method) < alpha).sum())


# ── one permutation (picklable, for joblib) ──────────────────────────────


def one_permutation(b, seed, age, extra, extra_cols, interactions, Zg, Ybar,
                    subject_id, wave, strata, methods, strict=False, mode="age"):
    """
    Fast methods on permutation b (b = 0: observed). Returns (b, {method: z}).
    mode "age":     permute age (permute_age), test `age`.
    mode "between": `age` is the within part and extra holds `age_between`;
                    permute age_between between children (permute_between),
                    test `age_between`. The change referee does not apply.
    """
    a, ex = age, extra
    if mode == "age":
        focus = "age"
        if b:
            a = permute_age(age, subject_id, wave, perm_rng(seed, b), strata)
    elif mode == "between":
        focus = "age_between"
        k = list(extra_cols).index("age_between")
        if b:
            ex = np.array(extra, dtype=np.float64, copy=True)
            col = permute_between(ex[:, k], subject_id, wave, perm_rng(seed, b), strata)
            ex[:, k] = col - col.mean()
    else:
        raise ValueError("mode must be 'age' or 'between'")
    X, names = build_design_matrix(a, ex, extra_cols, interactions)
    j = names.index(focus)
    out = {}
    if "lmm" in methods:
        out["lmm"] = lmm_z(Ybar, build_exog(X, Zg), subject_id, j, strict=strict)
    if "change" in methods and mode == "age":
        out["change"] = change_z(Ybar, X, subject_id, wave, j)[0]
    return b, out


def summarize(z_by_perm, method="BH", alpha=0.05):
    """
    z_by_perm: (B+1, C), row 0 = observed. Returns (summary dict, per-cell dict).
    Per cell: permutation p = (1 + #{b: |z_b| >= |z_obs|}) / (B + 1), and the
    max-T (family-wise) adjusted version using max_c |z_b|.
    Per-test rejection rate: share of cells with unadjusted p < alpha; under the
    null its mean over permutations should be alpha, and its SD across
    permutations shows how much the 120 correlated tests move together.
    """
    Z = np.asarray(z_by_perm, dtype=float)
    obs, null = Z[0], Z[1:]
    B = len(null)
    counts = np.array([sig_count(z, method, alpha) for z in null])
    maxz = np.nanmax(np.abs(null), axis=1) if B else np.array([])
    thr = float(np.quantile(maxz, 1 - alpha)) if B else np.nan
    a_obs = np.abs(obs)
    p_perm = (1 + (np.abs(null) >= a_obs[None, :]).sum(axis=0)) / (B + 1)
    p_maxt = (1 + (maxz[:, None] >= a_obs[None, :]).sum(axis=0)) / (B + 1)
    rate = lambda z: float(np.mean(z_to_pvals(z[np.isfinite(z)]) < alpha))
    rates = np.array([rate(z) for z in null])
    summary = {
        "observed_sig": sig_count(obs, method, alpha),
        "n_perm": B,
        "null_mean_sig": float(counts.mean()) if B else np.nan,
        "null_max_sig": int(counts.max()) if B else np.nan,
        "p_any_sig": float((counts > 0).mean()) if B else np.nan,
        "maxz_threshold": thr,
        "fwer_sig": int((p_maxt < alpha).sum()) if B else np.nan,
        "observed_reject_rate": rate(obs),
        "null_reject_rate": float(rates.mean()) if B else np.nan,
        "null_reject_rate_sd": float(rates.std(ddof=1)) if B > 1 else np.nan,
    }
    return summary, {"z": obs, "p_perm": p_perm, "p_maxT": p_maxt}
