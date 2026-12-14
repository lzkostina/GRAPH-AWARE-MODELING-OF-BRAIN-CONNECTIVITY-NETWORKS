"""Benchmark: cell-averaged linear mixed model.

For each cell, average the connectome over the cell's edges (equal weights)
and fit an ordinary LMM with a subject random intercept by REML:

    ybar_nc = x_n' beta_c + z_n' gamma_c + u_m(n) + e_n,
    u ~ N(0, tau_c^2),  e ~ N(0, sigma_c^2)

Wald z from the model-based SEs. Works for any number of waves and for
unbalanced panels. Requires statsmodels (pip install -e ".[lmm]").

Step by step (also usable from a notebook):

    Ybar = cell_means(Y, edges_per_cell)
    exog = build_exog(X, Z_site)
    est, se, info = fit_all_cells(Ybar, exog, subject_id)
    age_table = wald_table(est, se, x_names, "age")              # BH over cells
    tables = wald_table_global(est, se, x_names)                  # one BH over cells x covariates
"""
import time
import warnings

import numpy as np
import pandas as pd

from .inference import adjust_pvalues, adjust_pvalues_pooled, z_to_pvals


def cell_means(Y, edges_per_cell):
    """(N_obs, C): equal-weight average of each cell's edges."""
    return np.column_stack([Y[:, e].mean(axis=1) for e in edges_per_cell])


def build_exog(X, Z_site=None):
    """Design for the LMM: X (with intercept) plus site columns, which get
    cell-specific effects here."""
    return X if Z_site is None else np.column_stack([X, Z_site])


def fit_one_cell(y, exog, groups, strict=True):
    """
    REML random-intercept LMM for one cell average.

    The outcome and the columns are rescaled to unit SD for the optimizer;
    estimates, SEs and variance components are mapped back. (statsmodels flags
    "MLE may be on the boundary" whenever tau^2 < 0.01 in absolute units, which
    for raw connectivity values, with variances ~1e-3, is always; on the
    standardized outcome the check means tau^2 < 1% of Var(y).)
    Optimizers are tried in turn (bfgs, lbfgs, powell, nm).

    status:
      "ok"        converged, no warnings
      "boundary"  converged with the subject variance below 1% of Var(y): a
                  legitimate estimate (no detectable subject variance in this
                  cell), not a failure.
      "warning"   every optimizer tried raised another convergence warning;
                  the last fit is returned.
    strict=True: move on to the next optimizer on any other warning.
    strict=False: keep the first fit that runs, whatever its warnings.
    """
    from statsmodels.regression.mixed_linear_model import MixedLM
    from statsmodels.tools.sm_exceptions import ConvergenceWarning

    sd = exog.std(axis=0)
    sd[sd == 0] = 1.0
    Xs = exog / sd
    sy = float(np.std(y)) or 1.0
    ys = y / sy
    last = None
    for meth in ("bfgs", "lbfgs", "powell", "nm"):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                res = MixedLM(ys, Xs, groups=groups).fit(reml=True, method=meth)
            except (np.linalg.LinAlgError, ValueError) as e:
                last = e
                continue
        conv = [str(x.message) for x in w if issubclass(x.category, ConvergenceWarning)]
        boundary = any("boundary" in m for m in conv)
        other = [m for m in conv if "boundary" not in m]
        if res.converged and not other:
            status = "boundary" if boundary else "ok"
        else:
            status = "warning"
        last = (res, meth, status)
        if status != "warning" or not strict:
            break
    if isinstance(last, Exception):
        raise last
    res, meth, status = last
    return {"params": np.asarray(res.fe_params) * sy / sd,
            "bse": np.asarray(res.bse_fe) * sy / sd,
            "var_subject": float(np.asarray(res.cov_re)[0, 0]) * sy ** 2,
            "var_resid": float(res.scale) * sy ** 2,
            "reml_llf": float(res.llf) - len(y) * np.log(sy),
            "method": meth, "status": status, "converged": status != "warning"}


def _fmt(s):
    return f"{s:.0f}s" if s < 60 else f"{int(s // 60)}m{int(s % 60):02d}s"


def fit_all_cells(Ybar, exog, groups, cells=None, strict=True, verbose=True):
    """
    Fit every cell (or `cells`, e.g. range(3) for a quick test).
    Returns est, se as (C, k) arrays (NaN for cells not fitted) and a
    per-cell info DataFrame.
    """
    groups = np.asarray(groups)
    if len(groups) != Ybar.shape[0] or exog.shape[0] != Ybar.shape[0]:
        raise ValueError("Ybar, exog and groups must have the same number of rows")
    C, k = Ybar.shape[1], exog.shape[1]
    cells = range(C) if cells is None else list(cells)
    est, se = np.full((C, k), np.nan), np.full((C, k), np.nan)
    info, t0 = [], time.time()
    for i, c in enumerate(cells):
        f = fit_one_cell(Ybar[:, c], exog, groups, strict=strict)
        est[c], se[c] = f["params"], f["bse"]
        info.append({"cell": c, "var_subject": f["var_subject"], "var_resid": f["var_resid"],
                     "reml_llf": f["reml_llf"], "method": f["method"], "status": f["status"],
                     "converged": f["converged"]})
        if verbose:
            el = time.time() - t0
            print(f"  cell {c:3d} ({i + 1}/{len(cells)})  tau²={f['var_subject']:.2e}  "
                  f"σ²={f['var_resid']:.2e}"
                  f"{ {'ok': '', 'boundary': '  [tau² at boundary]', 'warning': '  [convergence warning]'}[f['status']] }  "
                  f"elapsed {_fmt(el)}, ETA {_fmt(el / (i + 1) * (len(cells) - i - 1))}")
    return est, se, pd.DataFrame(info)


def _table(est_j, se_j, p_adj, alpha, cell_labels, edges_per_cell):
    z = est_j / se_j
    t = pd.DataFrame({"cell": np.arange(len(z)), "estimate": est_j, "se": se_j, "z": z,
                      "p": z_to_pvals(z), "p_adj": p_adj, "significant": p_adj < alpha})
    if cell_labels is not None:
        t.insert(1, "system_a", [a for a, _ in cell_labels])
        t.insert(2, "system_b", [b for _, b in cell_labels])
    if edges_per_cell is not None:
        t.insert(3, "n_edges", [len(e) for e in edges_per_cell])
    return t


def _bh_finite(p, method):
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    out[ok] = adjust_pvalues(p[ok], method)
    return out


def wald_table(est, se, x_names, focus, cell_labels=None, edges_per_cell=None,
               alpha=0.05, method="BH"):
    """Per-cell Wald tests for ONE covariate; correction over its cells only."""
    j = list(x_names).index(focus)
    p = z_to_pvals(est[:, j] / se[:, j])
    return _table(est[:, j], se[:, j], _bh_finite(p, method), alpha, cell_labels, edges_per_cell)


def wald_table_global(est, se, x_names, family="all", cell_labels=None, edges_per_cell=None,
                      alpha=0.05, method="BH"):
    """
    One correction over all cells x all covariates in `family`
    ("all" = every covariate except the intercept). Cells not fitted (NaN)
    are left out of the correction.

    Returns {covariate: table}. Each table also carries the per-covariate
    correction as p_adj_within / significant_within for comparison.
    """
    names = list(x_names)
    if family == "all":
        family = [n for n in names if n != "intercept"]
    bad = [f for f in family if f not in names]
    if bad:
        raise ValueError(f"unknown covariates {bad}; available: {names}")
    fitted = np.isfinite(est).all(axis=1) & np.isfinite(se).all(axis=1)
    p = {f: z_to_pvals(est[fitted, names.index(f)] / se[fitted, names.index(f)]) for f in family}
    p_glob = adjust_pvalues_pooled(p, method)
    out = {}
    for f in family:
        j = names.index(f)
        p_adj = np.full(len(est), np.nan)
        p_adj[fitted] = p_glob[f]
        t = _table(est[:, j], se[:, j], p_adj, alpha, cell_labels, edges_per_cell)
        within = _bh_finite(t["p"].to_numpy(), method)
        t["p_adj_within"] = within
        t["significant_within"] = within < alpha
        out[f] = t
    return out


def summarize_tables(tables):
    """Significant-cell counts per covariate for a dict of Wald tables."""
    rows = []
    for f, t in tables.items():
        row = {"covariate": f, "significant": int(t["significant"].sum())}
        if "significant_within" in t:
            row["significant_within"] = int(t["significant_within"].sum())
        row["z_absmax"] = float(np.nanmax(np.abs(t["z"])))
        rows.append(row)
    return pd.DataFrame(rows)