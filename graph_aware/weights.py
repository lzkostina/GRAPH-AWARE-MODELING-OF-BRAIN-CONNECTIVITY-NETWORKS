"""Two-stage graph-aware model: cross-fitted edge weights, then the cell LMM.

Stage 1 (this module). For each cell c, summarize every observation by a
weighted average of the cell's edges, ybar_nc = w_c' y_nc with w_c'1 = 1:

  equal  w = 1/E_c                       (plain cell mean; = graph_aware.lmm.cell_means)
  diag   w proportional to 1/v_e         (diagonal V: noisier edges count less)
  block  w proportional to V_c^-1 1      (block V: also uses correlations between edges)

V_c is the covariance of the observation-level noise, estimated from each
child's deviations from their own mean (so child x cell effects, age and all
other child- or visit-level means do not enter), and for `block` shrunk toward
its diagonal, (1 - lam) S + lam diag(S), with lam chosen by cross-validation
for the weights (graph_aware.models.cv_shrinkage_lambda).

Cross-fitting. Children are split into n_folds folds. The weights applied to a
child's data are estimated only from the other folds, so the weights are
independent of the data they summarize, and the stage-2 standard errors do not
inherit the optimism of an in-sample V_c^-1 (the reason the one-stage block-V
fit is miscalibrated in large cells).

Stage 2 is the usual cell-averaged LMM (graph_aware.lmm) on ybar: random
intercept per child, fixed effects as configured. The weights do not depend on
age or any covariate, so permutation tests on ybar are exact as for cell means.

Estimand. With effects equal across a cell's edges, all three summaries
estimate the same cell effect; otherwise `diag` and `block` estimate a
precision-weighted average of the edge effects rather than the plain average.
"""
import time

import numpy as np
import pandas as pd

from .models import cv_shrinkage_lambda

SCHEMES = ("equal", "diag", "block")


def _folds(M, n_folds, seed):
    return np.random.default_rng(seed).permutation(M) % n_folds


def _within_rows(Yc, sid, T, cnt):
    """Each child's deviations from their own mean (children seen >= 2 times), centered."""
    M = cnt.size
    mu = np.zeros((M, Yc.shape[1]))
    np.add.at(mu, sid, Yc)
    D = Yc - (mu / np.maximum(cnt, 1)[:, None])[sid]
    ok = T[sid] >= 2
    return D, ok


def _block_weights(R, sid_tr, seed):
    lam = cv_shrinkage_lambda(R, sid_tr, seed=seed)
    S = R.T @ R / len(R)
    V = (1.0 - lam) * S
    V[np.diag_indices_from(V)] = np.diag(S)
    w = np.linalg.solve(V, np.ones(S.shape[0]))
    return w / w.sum(), lam


def crossfit_cell_averages(Y, subject_id, edges_per_cell, scheme="block", n_folds=2, seed=0,
                           verbose=True):
    """
    Y               (N, E) edge data (may be memory-mapped)
    subject_id      (N,) int 0..M-1
    edges_per_cell  list of edge-index arrays
    Returns (Ybar (N, C), info DataFrame per cell, weights) where weights[c] is
    an (n_folds, E_c) array: row k is applied to the children of fold k.
    """
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}")
    sid = np.asarray(subject_id)
    N, C = Y.shape[0], len(edges_per_cell)
    M = int(sid.max()) + 1
    T = np.bincount(sid, minlength=M)
    cnt = T.astype(float)
    fold = _folds(M, n_folds, seed)[sid]
    Ybar = np.empty((N, C))
    weights, rows = [], []
    t0 = time.time()
    work = np.array([len(e) ** 3 if scheme == "block" else len(e) for e in edges_per_cell], float)
    done = 0.0
    for c, e in enumerate(edges_per_cell):
        Yc = np.asarray(Y[:, e], dtype=np.float64)
        n = len(e)
        W = np.full((n_folds, n), 1.0 / n)
        lams = np.full(n_folds, np.nan)
        if scheme != "equal" and n > 1:
            D, ok = _within_rows(Yc, sid, T, cnt)
            for k in range(n_folds):
                tr = ok & (fold != k)
                R = D[tr] - D[tr].mean(axis=0)
                if scheme == "diag":
                    v = np.maximum((R ** 2).mean(axis=0), 1e-300)
                    W[k] = (1.0 / v) / (1.0 / v).sum()
                else:
                    W[k], lams[k] = _block_weights(R, sid[tr], seed + 1 + k)
        if scheme == "equal":
            Ybar[:, c] = Yc.mean(axis=1)               # bitwise = graph_aware.lmm.cell_means
        else:
            for k in range(n_folds):
                idx = fold == k
                Ybar[idx, c] = Yc[idx] @ W[k]
        weights.append(W)
        rows.append({"cell": c, "n_edges": n,
                     "lambda": float(np.nanmean(lams)) if np.isfinite(lams).any() else np.nan,
                     "lambda_by_fold": ";".join(f"{x:.2f}" for x in lams) if np.isfinite(lams).any() else "",
                     "eff_edges": float(np.mean(1.0 / (W ** 2).sum(axis=1))),
                     "max_abs_weight": float(np.abs(W).max()),
                     "share_negative": float((W < 0).mean())})
        done += work[c]
        if verbose and scheme != "equal" and (c == C - 1 or c % 10 == 9):
            el = time.time() - t0
            print(f"  weights ({scheme}): cell {c + 1}/{C}  elapsed {el:.0f}s, "
                  f"ETA {el / max(done, 1e-12) * (work.sum() - done):.0f}s", flush=True)
    return Ybar, pd.DataFrame(rows), weights
