"""Out-of-sample validation of the connectivity models.

Held-out *subjects* (all their waves together) are predicted from models fit
on the remaining subjects. Folds can be formed over subjects, families
(siblings never split across train/test) or sites (leave-one-site-out).

Everything that depends on the data is recomputed inside each fold from the
training rows only: centering of age and covariates, site dummy coding and
the site reference category. Subjects at a site absent from training get the
average site effect (centered site columns set to 0).

Metrics per model and fold:
  * RMSE over all held-out (observation, edge) entries
  * predictive R^2 against the training edge means (pooled and per cell)
  * per-edge correlation between observed and predicted, across held-out rows
  * predictive log-likelihood per held-out observation (diag / block-V only;
    this is the metric that sees the covariance, so it is where block-V and
    diagonal V differ. R^2 and RMSE only see the mean.)
"""
import time

import numpy as np
import pandas as pd

from .models import GraphAwareBlockVEM, GraphAwareRandomInterceptEM, build_design_matrix
from .cell_intercepts import GraphAwareBlockVCellInterceptEM, GraphAwareCellInterceptEM

MODELS = {"ols": None, "diag": GraphAwareRandomInterceptEM, "blockv": GraphAwareBlockVEM,
          "diag_cell": GraphAwareCellInterceptEM, "blockv_cell": GraphAwareBlockVCellInterceptEM}


def _fmt(s):
    s = float(s)
    if s < 60:
        return f"{s:.1f}s"
    if s < 3600:
        return f"{int(s // 60)}m{int(s % 60):02d}s"
    return f"{int(s // 3600)}h{int(s % 3600 // 60):02d}m"


# ── folds ────────────────────────────────────────────────────────────────

def make_folds(panel, group_by="subject", n_splits=5, random_state=42,
               family_col="rel_family_id", site_col="site_id_l"):
    """
    Returns a list of boolean test masks over the panel's observations.

    group_by:
      "subject" : k folds over subjects
      "family"  : k folds over families (subjects without a family ID are
                  their own family); siblings never straddle train/test
      "site"    : one fold per site (leave-one-site-out); n_splits ignored
    The grouping variable must be constant within subject.
    """
    cov = panel.covariates
    sid = panel.subject_id

    if group_by == "subject":
        g_subj = np.arange(panel.N_subjects).astype(str)
    else:
        col = {"family": family_col, "site": site_col}.get(group_by)
        if col is None:
            raise ValueError("group_by must be 'subject', 'family' or 'site'")
        if col not in cov.columns:
            raise KeyError(f"group_by='{group_by}' needs column '{col}' in the features")
        per = pd.DataFrame({"s": sid, "g": cov[col].astype(str).to_numpy(dtype=object).astype(str)})
        if group_by == "family":
            per.loc[cov[col].isna().values | (per["g"] == ""), "g"] = \
                "__self__" + per["s"].astype(str)
        n_per_subj = per.groupby("s")["g"].nunique()
        if (n_per_subj > 1).any():
            raise ValueError(f"'{col}' varies within subject for {(n_per_subj > 1).sum()} "
                             f"subjects; list it under time_invariant")
        g_subj = per.groupby("s")["g"].first().reindex(np.arange(panel.N_subjects)).to_numpy(dtype=object).astype(str)

    groups = np.unique(g_subj)
    if group_by == "site":
        assign = {g: k for k, g in enumerate(groups)}
    else:
        if n_splits > len(groups):
            raise ValueError(f"n_splits={n_splits} > number of groups ({len(groups)})")
        perm = np.random.default_rng(random_state).permutation(groups)
        assign = {g: k for k, part in enumerate(np.array_split(perm, n_splits)) for g in part}

    fold_of_subject = np.array([assign[g] for g in g_subj])
    n_folds = max(assign.values()) + 1
    masks = [fold_of_subject[sid] == k for k in range(n_folds)]
    labels = ([str(g) for g in groups] if group_by == "site"
              else [f"fold{k + 1}" for k in range(n_folds)])
    return masks, labels


# ── fold-specific inputs (train-only centering and coding) ───────────────

def fold_inputs(panel, mcfg, train):
    """
    Build (age, extra, global) for ALL rows using statistics from train rows.
    Returns dict of arrays plus names.
    """
    age_raw = panel.matrix([mcfg.get("age_col", "age")])[:, 0]
    age = age_raw - age_raw[train].mean()

    extra_cols = list(mcfg.get("extra_covariates", []) or [])
    extra = None
    if extra_cols:
        extra = panel.matrix(extra_cols)
        if mcfg.get("center_extra", True):
            extra = extra - extra[train].mean(axis=0)

    g_parts, g_names = [], []
    for col in mcfg.get("global_categorical", []) or []:
        vals = panel.covariates[col].astype(str).to_numpy(dtype=object).astype(str)
        levels = np.unique(vals[train])
        D = (vals[:, None] == levels[None, 1:]).astype(np.float64)    # drop first train level
        D = D - D[train].mean(axis=0)
        D[~np.isin(vals, levels)] = 0.0                               # unseen level -> average
        g_parts.append(D)
        g_names += [f"{col}_{lv}" for lv in levels[1:]]
    num = list(mcfg.get("global_numeric", []) or [])
    if num:
        M = panel.matrix(num)
        g_parts.append(M - M[train].mean(axis=0))
        g_names += num
    Zg = np.column_stack(g_parts) if g_parts else None
    return {"age": age, "extra": extra, "extra_cols": extra_cols, "Zg": Zg, "g_names": g_names}


# ── OLS comparator ───────────────────────────────────────────────────────

class _CellOLS:
    """Cell-mean OLS on [design, global columns], plus optional edge intercepts."""

    def __init__(self, edges_per_cell, E, interaction_specs, extra_names, edge_intercepts=True):
        self.epc, self.E = edges_per_cell, E
        self.inter, self.names, self.edge_int = interaction_specs, extra_names, edge_intercepts

    def _X(self, age, extra, Zg):
        X, _ = build_design_matrix(age, extra, self.names, self.inter)
        return X if Zg is None else np.column_stack([X, Zg])

    def fit(self, Y, age, extra, Zg):
        X = self._X(age, extra, Zg)
        XtX_inv_Xt = np.linalg.pinv(X.T @ X) @ X.T
        self.beta = np.zeros((len(self.epc), X.shape[1]))
        self.eta = np.zeros(self.E)
        for c, eidx in enumerate(self.epc):
            if len(eidx) == 0:
                continue
            self.beta[c] = XtX_inv_Xt @ Y[:, eidx].mean(axis=1)
            if self.edge_int:
                self.eta[eidx] = (Y[:, eidx] - (X @ self.beta[c])[:, None]).mean(axis=0)
        return self

    def predict_mean(self, age, extra, Zg):
        X = self._X(age, extra, Zg)
        mu = np.empty((X.shape[0], self.E))
        for c, eidx in enumerate(self.epc):
            if len(eidx):
                mu[:, eidx] = (X @ self.beta[c])[:, None] + self.eta[eidx][None, :]
        return mu


# ── main loop ────────────────────────────────────────────────────────────

def cross_validate(panel, cells, mcfg, interaction_specs=(), models=("ols", "diag", "blockv"),
                   group_by="subject", n_splits=5, random_state=42,
                   family_col="rel_family_id", site_col="site_id_l",
                   ols_edge_intercepts=True, verbose=True):
    """
    panel : Panel from stack_waves
    cells : CellStructure from build_cells_from_gordon
    mcfg  : the `model:` block of the config (age_col, extra_covariates,
            global_categorical, global_numeric, max_iter, tol, d_init)

    Returns dict with DataFrames: "folds", "cells", "summary".
    """
    bad = [m for m in models if m not in MODELS]
    if bad:
        raise ValueError(f"unknown models {bad}; choose from {list(MODELS)}")

    masks, labels = make_folds(panel, group_by, n_splits, random_state, family_col, site_col)
    Y, sid, epc, C, E = panel.Y, panel.subject_id, cells.edges_per_cell, cells.C, cells.E
    K = len(masks)

    acc = {m: {"sse_c": np.zeros(C), "base_c": np.zeros(C), "n_c": np.zeros(C),
               "r2_cf": np.full((K, C), np.nan), "zsum": np.zeros(E), "zn": np.zeros(E)}
           for m in models}
    fold_rows = []
    t0 = time.time()
    if verbose:
        print(f"CV: {K} folds by {group_by}, models {list(models)}, "
              f"{panel.N_subjects} subjects / {panel.N_obs} observations, E={E}")

    for k, test in enumerate(masks):
        train = ~test
        inp = fold_inputs(panel, mcfg, train)
        tr = lambda a: None if a is None else a[train]
        te = lambda a: None if a is None else a[test]
        Y_tr, Y_te = Y[train], Y[test]
        base = Y_tr.mean(axis=0)
        r_base = Y_te - base[None, :]
        base_sq = r_base ** 2
        n_te_subj = len(np.unique(sid[test]))

        for m in models:
            tf = time.time()
            if m == "ols":
                mdl = _CellOLS(epc, E, interaction_specs, inp["extra_cols"], ols_edge_intercepts)
                mdl.fit(Y_tr, tr(inp["age"]), tr(inp["extra"]), tr(inp["Zg"]))
                mu = mdl.predict_mean(te(inp["age"]), te(inp["extra"]), te(inp["Zg"]))
                pll = np.nan
            else:
                mdl = MODELS[m](
                    Y=Y_tr, age=tr(inp["age"]), subject_id=sid[train],
                    cell_id_of_edge=cells.cell_id_of_edge, edges_per_cell=epc,
                    extra_covariates=tr(inp["extra"]), covariate_names=inp["extra_cols"] or None,
                    global_covariates=tr(inp["Zg"]), global_covariate_names=inp["g_names"] or None,
                    interaction_specs=list(interaction_specs),
                    max_iter=mcfg.get("max_iter", 50), tol=float(mcfg.get("tol", 1e-6)),
                    d_init=mcfg.get("d_init", "moments"), verbose=False).fit()
                mu = mdl.predict_mean(te(inp["age"]), te(inp["extra"]), te(inp["Zg"]))
                pll = mdl.predictive_log_likelihood(Y_te, te(inp["age"]), sid[test],
                                                    te(inp["extra"]), te(inp["Zg"]))
            fit_t = time.time() - tf

            res_sq = (Y_te - mu) ** 2
            a = acc[m]
            for c, eidx in enumerate(epc):
                if len(eidx) == 0:
                    continue
                s_m, s_b = res_sq[:, eidx].sum(), base_sq[:, eidx].sum()
                a["sse_c"][c] += s_m; a["base_c"][c] += s_b; a["n_c"][c] += res_sq.shape[0] * len(eidx)
                if s_b > 0:
                    a["r2_cf"][k, c] = 1 - s_m / s_b
            yt = Y_te - Y_te.mean(axis=0); yh = mu - mu.mean(axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                r = (yt * yh).sum(0) / np.sqrt((yt ** 2).sum(0) * (yh ** 2).sum(0))
            ok = np.isfinite(r)
            a["zsum"][ok] += np.arctanh(np.clip(r[ok], -0.999999, 0.999999)); a["zn"][ok] += 1

            sse, sseb = res_sq.sum(), base_sq.sum()
            fold_rows.append({"model": m, "fold": labels[k], "n_test_subjects": n_te_subj,
                              "n_test_obs": int(test.sum()),
                              "rmse": float(np.sqrt(sse / res_sq.size)),
                              "r2": float(1 - sse / sseb),
                              "pll_per_obs": float(pll / test.sum()) if np.isfinite(pll) else np.nan,
                              "fit_seconds": round(fit_t, 2)})

        if verbose:
            el = time.time() - t0
            line = "  ".join(f"{r['model']}: R²={r['r2']:.4f}"
                             + (f" PLL/obs={r['pll_per_obs']:.1f}" if np.isfinite(r["pll_per_obs"]) else "")
                             for r in fold_rows[-len(models):])
            print(f"  [{k + 1:>2}/{K}] {labels[k]:>10s} ({n_te_subj} subj) | {line} | "
                  f"elapsed {_fmt(el)}, ETA {_fmt(el / (k + 1) * (K - k - 1))}")

    folds = pd.DataFrame(fold_rows)
    cell_rows, summ = [], []
    for m in models:
        a = acc[m]
        with np.errstate(invalid="ignore", divide="ignore"):
            r2_c = np.where(a["base_c"] > 0, 1 - a["sse_c"] / a["base_c"], np.nan)
            rmse_c = np.sqrt(a["sse_c"] / a["n_c"])
            z_e = np.where(a["zn"] > 0, a["zsum"] / a["zn"], np.nan)
        pos_all = (np.isfinite(a["r2_cf"]) & (a["r2_cf"] > 0)).all(axis=0)
        for c, eidx in enumerate(epc):
            zc = z_e[eidx]; zc = zc[np.isfinite(zc)]
            cell_rows.append({"model": m, "cell": c,
                              "system_a": int(cells.cells[c, 0]), "system_b": int(cells.cells[c, 1]),
                              "n_edges": len(eidx), "r2_pooled": r2_c[c], "rmse": rmse_c[c],
                              "r_edge_mean": float(np.tanh(zc.mean())) if zc.size else np.nan,
                              "r2_positive_all_folds": bool(pos_all[c])})
        f = folds[folds.model == m]
        summ.append({"model": m, "folds": len(f),
                     "r2_pooled": float(1 - a["sse_c"].sum() / a["base_c"].sum()),
                     "r2_mean": f.r2.mean(), "r2_sd": f.r2.std(ddof=1),
                     "rmse_mean": f.rmse.mean(),
                     "pll_per_obs_mean": f.pll_per_obs.mean(),
                     "cells_r2_pos": int((r2_c > 0).sum()),
                     "cells_r2_pos_all_folds": int(pos_all.sum())})
    summary = pd.DataFrame(summ)
    if verbose:
        print(f"\nCV summary ({K} folds by {group_by}; total {_fmt(time.time() - t0)}):")
        print(summary.to_string(index=False, float_format=lambda v: f"{v:.5g}"))
    return {"folds": folds, "cells": pd.DataFrame(cell_rows), "summary": summary}