"""Phase 1: permutation null. Synthetic checks before any real-data run."""
import importlib.util
import json
import pathlib

import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip("statsmodels")
pytest.importorskip("joblib")

import graph_aware as G
from graph_aware import permutation as PM
from graph_aware.lmm import cell_means
from graph_aware.models import build_design_matrix
from graph_aware.simulate import simulate_panel

ROOT = pathlib.Path(__file__).parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def _panel(n=200, waves=3, p_missing=0.25, seed=1, **kw):
    w, regions, truth = simulate_panel(n_subjects=n, n_waves=waves, n_rois=16, n_systems=4,
                                       p_missing_wave=p_missing, seed=seed, **kw)
    P = G.stack_waves(w, time_invariant=["site_id_l", "sex"], verbose=False)
    cs = G.build_cells_from_gordon(regions, P.Y.shape[1])
    return P, cs, truth


def _strata(P):
    s = pd.Series(P.covariates["site_id_l"].to_numpy()).groupby(P.subject_id).first()
    return s.to_numpy()


# ── the permutation scheme ───────────────────────────────────────────────

@pytest.mark.parametrize("waves,p_missing", [(2, 0.0), (3, 0.3)])
def test_permutation_reassigns_whole_trajectories(waves, p_missing):
    P, _, _ = _panel(waves=waves, p_missing=p_missing)
    age, sid, wave, strata = P.matrix(["age"])[:, 0], P.subject_id, P.wave, _strata(P)
    a = PM.permute_age(age, sid, wave, PM.perm_rng(0, 1), strata)
    T = np.bincount(sid)
    traj = {m: tuple(sorted(age[sid == m])) for m in range(P.N_subjects)}
    for m in range(P.N_subjects):
        got = tuple(sorted(a[sid == m]))
        donors = [k for k in range(P.N_subjects)
                  if T[k] == T[m] and strata[k] == strata[m] and traj[k] == got]
        assert donors, f"child {m} got ages from no child with the same visit count and site"
    # the ages are only reassigned, never changed
    assert np.allclose(np.sort(a), np.sort(age))
    assert not np.allclose(a, age)


def test_permutation_reproducible_and_independent_streams():
    P, _, _ = _panel()
    args = (P.matrix(["age"])[:, 0], P.subject_id, P.wave)
    a1 = PM.permute_age(*args, PM.perm_rng(7, 3))
    assert np.array_equal(a1, PM.permute_age(*args, PM.perm_rng(7, 3)))
    assert not np.array_equal(a1, PM.permute_age(*args, PM.perm_rng(7, 4)))


def test_two_waves_swap_half_the_children():
    P, _, _ = _panel(n=2000, waves=2, p_missing=0.0)
    age, sid, wave = P.matrix(["age"])[:, 0], P.subject_id, P.wave
    a = PM.permute_age(age, sid, wave, PM.perm_rng(0, 1))
    first_is_older = np.array([a[(sid == m) & (wave == 0)][0] > a[(sid == m) & (wave == 1)][0]
                               for m in range(P.N_subjects)])
    assert 0.45 < first_is_older.mean() < 0.55       # within-child order is random


# ── the model-free referee ───────────────────────────────────────────────

def test_change_scores_match_statsmodels_hc1():
    sm = pytest.importorskip("statsmodels.api")
    P, cs, _ = _panel(waves=2, p_missing=0.0)
    Ybar = cell_means(P.Y, cs.edges_per_cell)
    age = P.centered("age"); fd = P.matrix(["meanFD"])[:, 0]; fd -= fd.mean()
    sex = P.matrix(["sex"])[:, 0]; sex -= sex.mean()
    X, names = build_design_matrix(age, np.column_stack([fd, sex]), ["meanFD", "sex"], [("age", "sex")])
    z, kind = PM.change_z(Ybar, X, P.subject_id, P.wave)
    assert kind == "change"
    i0, i1 = (np.flatnonzero(P.wave == t) for t in (0, 1))
    i0, i1 = i0[np.argsort(P.subject_id[i0])], i1[np.argsort(P.subject_id[i1])]
    Dm = X[i1] - X[i0]
    Dm = Dm[:, [names.index(n) for n in ("age", "meanFD", "age:sex")]]   # sex, intercept drop out
    ref = [sm.OLS(Ybar[i1, c] - Ybar[i0, c], Dm).fit(cov_type="HC1").tvalues[0] for c in range(cs.C)]
    assert np.allclose(z, ref, rtol=1e-8)


def test_within_estimator_matches_statsmodels_cluster():
    sm = pytest.importorskip("statsmodels.api")
    P, cs, _ = _panel(waves=3, p_missing=0.3)
    Ybar = cell_means(P.Y, cs.edges_per_cell)
    X, names = build_design_matrix(P.centered("age"))
    z, kind = PM.change_z(Ybar, X, P.subject_id, P.wave)
    assert kind == "within"
    sid = P.subject_id
    dm = lambda v: v - pd.Series(v).groupby(sid).transform("mean").to_numpy()
    xa = dm(X[:, 1])
    ref = [sm.OLS(dm(Ybar[:, c]), xa[:, None]).fit(cov_type="cluster", cov_kwds={"groups": sid}).tvalues[0]
           for c in range(cs.C)]
    assert np.allclose(z, ref, rtol=1e-8)


# ── calibration and power on synthetic data ──────────────────────────────

def _run_perms(P, cs, B, seed=0):
    Ybar = cell_means(P.Y, cs.edges_per_cell)
    age = P.centered("age")
    res = [PM.one_permutation(b, seed, age, None, [], [], None, Ybar, P.subject_id, P.wave,
                              None, ["lmm", "change"]) for b in range(B + 1)]
    return {m: np.array([zs[m] for _, zs in res]) for m in ("lmm", "change")}


def test_null_is_calibrated_and_planted_effect_found():
    # no age effect anywhere: observed and permuted data alike give ~0 cells
    P0, cs0, _ = _panel(n=300, waves=3, seed=11, age_effect_sd=0.0)
    Z0 = _run_perms(P0, cs0, B=10)
    for m, Z in Z0.items():
        s, _ = PM.summarize(Z)
        assert s["observed_sig"] <= 1 and s["null_mean_sig"] <= 0.5, (m, s)
    # age effect in 8 of 10 cells: found in the observed data, gone under permutation
    P1, cs1, truth = _panel(n=300, waves=3, seed=12, age_effect_sd=0.004, n_null_cells=2)
    Z1 = _run_perms(P1, cs1, B=10)
    for m, Z in Z1.items():
        s, cells = PM.summarize(Z)
        assert s["observed_sig"] >= 6, (m, s)
        assert s["null_mean_sig"] <= 0.5, (m, s)
        real = np.flatnonzero(truth["alpha"][:, 1] != 0)
        assert (cells["p_perm"][real] <= 1 / 11 + 1e-12).mean() >= 0.75   # smallest possible p with B=10


# ── the script ───────────────────────────────────────────────────────────

def test_script_end_to_end_and_resume(tmp_path):
    cfg = yaml.safe_load(open(ROOT / "examples" / "example_config.yaml"))
    ex = ROOT / "examples"
    cfg["parcellation"] = str(ex / cfg["parcellation"])
    for w in cfg["waves"]:
        w["features"], w["connectomes"] = str(ex / w["features"]), str(ex / w["connectomes"])
    cfg["model"].update(extra_covariates=["sex", "meanFD"], interactions=[["age", "sex"]], type="diag",
                        max_iter=20)
    cfg["inference"].update(focus=["age"], adjust_scope="per_covariate")
    cfg["output_dir"] = str(tmp_path / "out")
    cfg["lmm"] = {"strict": False}
    cfg["permutation"] = {"B": 4, "n_jobs": 1, "seed": 3, "graph_aware_B": 1}
    p = tmp_path / "cfg.yaml"; yaml.safe_dump(cfg, open(p, "w"))

    pn = _script("permutation_null")
    s1 = pn.main([str(p)])
    out = tmp_path / "out" / "permutation_null"
    z = pd.read_csv(out / "perm_z.csv")
    C = 10
    assert set(z["method"]) == {"lmm", "change", "graph_aware"}
    assert len(z) == C * (5 + 5 + 2)
    assert set(s1["method"]) == {"lmm", "change", "graph_aware"}
    for f in ("perm_summary.csv", "perm_counts.csv", "perm_cells_lmm.csv", "data_manifest.json"):
        assert (out / f).exists()

    # observed LMM row = what cell_average_lmm.py reports
    _script("cell_average_lmm").main(str(p))
    t = pd.read_csv(tmp_path / "out" / "cell_average_lmm" / "cells_age.csv")
    assert np.allclose(z.query("method == 'lmm' and perm == 0").sort_values("cell")["z"], t["z"], rtol=1e-10)

    # rerun: nothing recomputed; larger B: only the new permutations
    pn.main([str(p)])
    assert len(pd.read_csv(out / "perm_z.csv")) == len(z)
    pn.main([str(p), "--B", "6", "--graph-aware-B", "1"])
    z2 = pd.read_csv(out / "perm_z.csv")
    assert len(z2) == C * (7 + 7 + 2)
    assert z2.merge(z, on=["perm", "method", "cell"], suffixes=("", "_old")).eval("z == z_old").all()
