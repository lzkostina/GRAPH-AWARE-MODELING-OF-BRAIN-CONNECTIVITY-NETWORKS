"""Phase 2: within/between split of age, tested on synthetic data first.

Data from simulate_panel have the same within- and between-child age slope
(alpha_c). Adding gamma_c * (person-mean age - its mean) to the edges of a cell
makes the between slope alpha_c + gamma_c there, the within slope unchanged.
"""
import importlib.util
import pathlib

import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip("statsmodels")

import graph_aware as G
from graph_aware import data as D
from graph_aware import permutation as PM
from graph_aware.inference import adjust_pvalues, z_to_pvals
from graph_aware.lmm import build_exog, cell_means, fit_all_cells
from graph_aware.models import build_design_matrix
from graph_aware.simulate import simulate_panel

ROOT = pathlib.Path(__file__).parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def _panel(gamma=None, cancel_between=False, n=400, seed=21, age_sd=0.003, p_missing=0.25):
    """gamma: (C,) extra between-only slope per cell. cancel_between: remove the
    between part entirely (between slope 0, within slope alpha)."""
    w, regions, truth = simulate_panel(n_subjects=n, n_waves=3, n_rois=16, n_systems=4,
                                       p_missing_wave=p_missing, age_effect_sd=age_sd, seed=seed)
    P = G.stack_waves(w, time_invariant=["site_id_l", "sex"], verbose=False)
    cs = G.build_cells_from_gordon(regions, P.Y.shape[1])
    D.add_age_split(P, "Subject", "age")
    pm = P.covariates["age_between"].to_numpy()
    pmc = pm - pm.mean()
    Y = P.Y.copy()
    slope = np.zeros(cs.C) if gamma is None else np.asarray(gamma, float)
    if cancel_between:
        slope = slope - truth["alpha"][:, 1]
    for c, e in enumerate(cs.edges_per_cell):
        Y[:, e] += (slope[c] * pmc)[:, None]
    P.Y = Y
    return P, cs, truth


def _lmm(P, cs, form):
    wi = P.covariates["age_within"].to_numpy(); wi = wi - wi.mean()
    be = P.covariates["age_between"].to_numpy(); be = be - be.mean()
    age = wi if form == "split" else P.centered("age")
    X, names = build_design_matrix(age, be[:, None], ["age_between"])
    est, se, _ = fit_all_cells(cell_means(P.Y, cs.edges_per_cell), X, P.subject_id, strict=False, verbose=False)
    return est, se, names


def _sig(z, alpha=0.05):
    return adjust_pvalues(z_to_pvals(z)) < alpha


# ── the between permutation ──────────────────────────────────────────────

def test_permute_between_keeps_deviations_and_reassigns_means():
    P, cs, _ = _panel()
    sid, wave = P.subject_id, P.wave
    strata = pd.Series(P.covariates["site_id_l"].to_numpy()).groupby(sid).first().to_numpy()
    pm = P.covariates["age_between"].to_numpy()
    new = PM.permute_between(pm, sid, wave, PM.perm_rng(0, 1), strata)
    T = np.bincount(sid)
    old_c = pd.Series(pm).groupby(sid).first().to_numpy()
    new_c = pd.Series(new).groupby(sid).first().to_numpy()
    assert (pd.Series(new).groupby(sid).nunique() == 1).all()          # constant within child
    for m in range(P.N_subjects):                                     # donor: same T and site
        assert np.any(np.isclose(old_c, new_c[m]) & (T == T[m]) & (strata == strata[m]))
    assert not np.allclose(new, pm)
    with pytest.raises(ValueError):
        PM.permute_between(P.covariates["age"].to_numpy(), sid, wave, PM.perm_rng(0, 1))


# ── the split itself on synthetic data ──────────────────────────────────

def test_within_slope_recovered_and_mundlak_flags_planted_cells():
    C = 10
    gamma = np.zeros(C); planted = np.array([1, 4, 7]); gamma[planted] = 0.02
    P, cs, truth = _panel(gamma=gamma)
    est, se, names = _lmm(P, cs, "split")
    w = names.index("age")
    assert np.corrcoef(est[:, w], truth["alpha"][:, 1])[0, 1] > 0.95                # within slope = true slope
    assert np.all(np.abs(est[:, w] - truth["alpha"][:, 1]) < 4 * se[:, w])
    est_m, se_m, names_m = _lmm(P, cs, "mundlak")
    k = names_m.index("age_between")
    sig = _sig(est_m[:, k] / se_m[:, k])
    assert set(np.flatnonzero(sig)) == set(planted)                                 # exactly the planted cells
    assert np.allclose(est_m[planted, k], gamma[planted], atol=4 * se_m[planted, k].max())


# ── permutation for the between slope ───────────────────────────────────

def _between_perms(P, cs, B=10):
    wi = P.covariates["age_within"].to_numpy(); wi = wi - wi.mean()
    be = P.covariates["age_between"].to_numpy(); be = be - be.mean()
    Ybar = cell_means(P.Y, cs.edges_per_cell)
    res = [PM.one_permutation(b, 0, wi, be[:, None], ["age_between"], [], None, Ybar,
                              P.subject_id, P.wave, None, ["lmm", "change"], mode="between")
           for b in range(B + 1)]
    assert all(set(z) == {"lmm"} for _, z in res)                                   # change skipped
    return np.array([z["lmm"] for _, z in res])


def test_between_permutation_calibrated_and_powerful():
    # within-only age effect: between slope 0 in every cell
    P0, cs0, _ = _panel(cancel_between=True, seed=31)
    s0, _ = PM.summarize(_between_perms(P0, cs0))
    assert s0["observed_sig"] <= 1 and s0["null_mean_sig"] <= 0.5, s0
    assert abs(s0["null_reject_rate"] - 0.05) < 0.04, s0
    # between slope 0.02 in all 10 cells (within slope unchanged): found, gone under permutation.
    # Balanced panel: with unbalanced visits the shuffle keeps the person-mean differences
    # between children seen 2 and 3 times, so part of a true between effect survives it.
    P1, cs1, _ = _panel(gamma=np.full(10, 0.02), cancel_between=True, seed=32, p_missing=0.0)
    # (The planted signal is shared by all cells, so permuted z's move together; under a true
    # effect the per-cell permutation p is the check, not the null count.)
    s1, cells = PM.summarize(_between_perms(P1, cs1))
    assert s1["observed_sig"] >= 8, s1
    assert (cells["p_perm"] <= 1 / 11 + 1e-12).all()


def test_rejection_rate_summary():
    rng = np.random.default_rng(0)
    Z = rng.standard_normal((401, 120))
    s, _ = PM.summarize(Z)
    assert abs(s["null_reject_rate"] - 0.05) < 0.005
    assert 0 < s["null_reject_rate_sd"] < 0.04


# ── the script, mode: between ───────────────────────────────────────────

def test_script_between_mode_matches_within_between(tmp_path):
    cfg = yaml.safe_load(open(ROOT / "examples" / "example_config.yaml"))
    ex = ROOT / "examples"
    cfg["parcellation"] = str(ex / cfg["parcellation"])
    for w in cfg["waves"]:
        w["features"], w["connectomes"] = str(ex / w["features"]), str(ex / w["connectomes"])
    cfg["model"].update(extra_covariates=["sex"], interactions=[["age", "sex"]], type="diag", max_iter=20)
    cfg["inference"].update(focus=["age"], adjust_scope="per_covariate")
    cfg["within_between"] = {"form": "split", "lmm": True}
    cfg["lmm"] = {"strict": False}
    cfg["output_dir"] = str(tmp_path / "out")
    cfg["permutation"] = {"B": 3, "n_jobs": 1, "mode": "between", "methods": ["lmm", "change"], "graph_aware_B": 1}
    p = tmp_path / "cfg.yaml"; yaml.safe_dump(cfg, open(p, "w"))

    summ = _script("permutation_null").main([str(p)])
    out = tmp_path / "out" / "permutation_null_between"
    z = pd.read_csv(out / "perm_z.csv")
    assert set(z["method"]) == {"lmm", "graph_aware"}
    assert {"null_reject_rate", "null_reject_rate_sd", "observed_reject_rate"} <= set(summ.columns)

    _script("within_between").main(str(p))
    wb = tmp_path / "out" / "within_between_split"
    t_lmm = pd.read_csv(wb / "cell_average_lmm" / "cells_age_between.csv")
    t_ga = pd.read_csv(wb / "cells_age_between.csv")
    obs = lambda m: z.query(f"method == '{m}' and perm == 0").sort_values("cell")["z"].to_numpy()
    assert np.allclose(obs("lmm"), t_lmm["z"], rtol=1e-8)
    assert np.allclose(obs("graph_aware"), t_ga["z"], rtol=1e-8)
