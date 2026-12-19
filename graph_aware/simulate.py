"""Synthetic longitudinal connectomes drawn from the block-V model.

Lets anyone run the full pipeline and tests without access to real data.
"""
import numpy as np
import pandas as pd

from .cells import map_edges_to_cells


def simulate_panel(
    n_subjects=300,
    n_waves=3,
    n_rois=24,
    n_systems=4,
    p_missing_wave=0.15,
    wave_gap_months=24.0,
    d=0.02,
    v=0.05,
    within_cell_corr=0.3,
    age_effect_sd=0.002,
    n_null_cells=None,
    n_sites=4,
    site_effect_sd=0.02,
    d_cell=0.0,
    sex_effect_sd=0.0,
    v_spread=0.0,
    edge_age_sd=0.0,
    seed=0,
):
    """
    Returns (waves, regions, truth).

    waves   : list of {"features": DataFrame, "connectomes": ndarray}, the same
              input format `stack_waves` expects for real data.
    regions : DataFrame with NetworkNumber / Community per ROI.
    truth   : dict with true alpha (C, 2), d, site effects, CellStructure.

    Each subject is observed at wave 0 and, independently with probability
    1 - p_missing_wave, at each later wave, so the panel is unbalanced.
    Residuals are equicorrelated within each cell (correlation
    `within_cell_corr`), independent across cells.

    d_cell        : variance of subject x cell random intercepts u_{m,c}, shared
                    across a subject's waves and the cell's edges (scalar, or one
                    value per cell); 0 = only the shared intercept b_m (variance d).
    sex_effect_sd : SD of per-cell sex effects (sex coded 1/2, centered); 0 = none.
    v_spread      : edge variances v * exp(v_spread * z - v_spread^2 / 2), z ~ N(0, 1),
                    so edges are unequally noisy and V^-1-weighting can gain over
                    equal weights; 0 = all edges have variance v.
    edge_age_sd   : SD of edge-level deviations of the age effect around the cell's
                    effect (scalar or one value per cell), centered within each cell
                    so the cell average stays alpha[c, 1]; 0 = one age effect per cell.
    """
    rng = np.random.default_rng(seed)
    if n_rois < 2 * n_systems:
        raise ValueError("need at least 2 ROIs per system")
    # every system gets >= 2 ROIs, so no cell is empty
    extra = rng.integers(0, n_systems, size=n_rois - 2 * n_systems)
    sizes = 2 + np.bincount(extra, minlength=n_systems)
    systems = np.repeat(np.arange(1, n_systems + 1), sizes)
    regions = pd.DataFrame({
        "ParcelID": np.arange(1, n_rois + 1),
        "NetworkNumber": systems,
        "Community": [f"Sys{s}" for s in systems],
    })
    cs = map_edges_to_cells(systems)
    E, C = cs.E, cs.C

    alpha = np.zeros((C, 2))
    alpha[:, 0] = rng.normal(0.2, 0.1, C)
    alpha[:, 1] = rng.normal(0.0, age_effect_sd, C)
    if n_null_cells is None:
        n_null_cells = C // 2
    null_cells = rng.choice(C, size=n_null_cells, replace=False)
    alpha[null_cells, 1] = 0.0

    eta = rng.normal(0, 0.05, E)
    for eidx in cs.edges_per_cell:
        eta[eidx] -= eta[eidx].mean()

    site = rng.integers(0, n_sites, n_subjects)
    site_eff = np.r_[0.0, rng.normal(0, site_effect_sd, n_sites - 1)]
    sex = rng.integers(1, 3, n_subjects)
    age0 = rng.normal(119.0, 7.5, n_subjects)                   # months
    b = rng.normal(0, np.sqrt(d), n_subjects)
    d_cell = np.broadcast_to(np.asarray(d_cell, dtype=float), (C,))
    u = (rng.standard_normal((n_subjects, C)) * np.sqrt(d_cell)[None, :] if np.any(d_cell > 0)
         else np.zeros((n_subjects, C)))          # no draw: same random stream as before
    sex_eff = rng.normal(0, sex_effect_sd, C) if sex_effect_sd > 0 else np.zeros(C)

    rho = within_cell_corr
    sd_e = (np.sqrt(v * np.exp(v_spread * rng.standard_normal(E) - v_spread ** 2 / 2)) if v_spread > 0
            else np.full(E, np.sqrt(v)))           # no draw when 0: same random stream as before
    edge_age_sd = np.broadcast_to(np.asarray(edge_age_sd, dtype=float), (C,))
    age_dev = np.zeros(E)
    if np.any(edge_age_sd > 0):                   # no draw when 0: same random stream as before
        xi = rng.standard_normal(E)
        for c, eidx in enumerate(cs.edges_per_cell):
            if len(eidx) > 1:
                age_dev[eidx] = edge_age_sd[c] * (xi[eidx] - xi[eidx].mean()) / xi[eidx].std()

    chol = [np.linalg.cholesky(sd_e[e][:, None] * ((1 - rho) * np.eye(len(e)) + rho) * sd_e[e][None, :])
            for e in cs.edges_per_cell]

    waves = []
    ids = np.array([f"SUBJ{i:05d}" for i in range(n_subjects)])
    for t in range(n_waves):
        present = np.ones(n_subjects, bool) if t == 0 else rng.random(n_subjects) > p_missing_wave
        idx = np.flatnonzero(present)
        n = len(idx)
        age = age0[idx] + t * wave_gap_months + rng.normal(0, 2.0, n)
        age_c = age - 131.0                                       # approx. pooled mean
        Y = np.empty((n, E))
        for c, eidx in enumerate(cs.edges_per_cell):
            mu = alpha[c, 0] + alpha[c, 1] * age_c + sex_eff[c] * (sex[idx] - 1.5) + u[idx, c]
            Y[:, eidx] = (mu[:, None] + eta[eidx][None, :] + age_c[:, None] * age_dev[eidx][None, :]
                          + rng.standard_normal((n, len(eidx))) @ chol[c].T)
        Y += (b[idx] + site_eff[site[idx]])[:, None]
        feats = pd.DataFrame({
            "Subject": ids[idx],
            "age": age,
            "sex": sex[idx],
            "site_id_l": [f"site{s + 1:02d}" for s in site[idx]],
            "meanFD": np.abs(rng.normal(0.1, 0.03, n)),
        })
        waves.append({"features": feats, "connectomes": Y})

    truth = {"alpha": alpha, "eta": eta, "d": d, "d_cell": np.array(d_cell), "sex_effects": sex_eff,
             "site_effects": site_eff, "edge_age_effects": alpha[cs.cell_id_of_edge, 1] + age_dev,
             "null_cells": np.sort(null_cells), "cells": cs, "age_center": 131.0}
    return waves, regions, truth