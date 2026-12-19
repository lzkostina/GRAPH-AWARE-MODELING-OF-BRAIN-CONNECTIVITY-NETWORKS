"""Two-stage model: cross-fitted weighted cell averages + cell LMM."""
import importlib.util
import pathlib

import numpy as np
import pandas as pd
import pytest
import yaml

import graph_aware as G
from graph_aware.lmm import cell_means
from graph_aware.simulate import simulate_panel
from graph_aware.weights import crossfit_cell_averages, _folds

ROOT = pathlib.Path(__file__).parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def _big_cells(seed, age_sd=0.0, n=150):
    """Cells of 36-210 edges for 300 observations (like ABCD's largest cells relative
    to N), unequally noisy edges, subject x cell effects."""
    w, reg, truth = simulate_panel(n_subjects=n, n_waves=2, n_rois=40, n_systems=3, p_missing_wave=0.0,
                                   d=0.0, d_cell=0.01, within_cell_corr=0.3, v_spread=0.8,
                                   age_effect_sd=age_sd, n_null_cells=0 if age_sd else None, seed=seed)
    P = G.stack_waves(w, time_invariant=["site_id_l", "sex"], verbose=False)
    return P, G.build_cells_from_gordon(reg, P.Y.shape[1]), truth


def test_equal_is_cell_means_and_weights_sum_to_one():
    P, cs, _ = _big_cells(1)
    Yb, info, W = crossfit_cell_averages(P.Y, P.subject_id, cs.edges_per_cell, "equal", verbose=False)
    assert np.array_equal(Yb, cell_means(P.Y, cs.edges_per_cell))
    for scheme in ("diag", "block"):
        Yb, info, W = crossfit_cell_averages(P.Y, P.subject_id, cs.edges_per_cell, scheme, verbose=False)
        assert all(np.allclose(w.sum(axis=1), 1.0) for w in W)
        assert np.isfinite(Yb).all() and len(info) == cs.C
    assert info["lambda"].between(0, 1).all()


def test_weights_never_use_the_childs_own_data():
    P, cs, _ = _big_cells(2)
    sid = P.subject_id
    fold = _folds(sid.max() + 1, 2, 0)[sid]
    Yb, _, W = crossfit_cell_averages(P.Y, sid, cs.edges_per_cell, "block", verbose=False)
    Y2 = P.Y.copy()
    rng = np.random.default_rng(0)
    Y2[fold == 0] += rng.normal(0, 0.5, Y2[fold == 0].shape)        # change fold-0 children only
    Yb2, _, W2 = crossfit_cell_averages(Y2, sid, cs.edges_per_cell, "block", verbose=False)
    for c in range(cs.C):
        assert np.allclose(W[c][0], W2[c][0])                         # fold-0 weights come from fold 1
        assert not np.allclose(W[c][1], W2[c][1])                     # fold-1 weights do change
        e = cs.edges_per_cell[c]
        assert np.allclose(Yb2[fold == 0, c], Y2[fold == 0][:, e] @ W[c][0])


def _rates(age_sd, reps=12):
    from graph_aware.lmm import fit_all_cells
    out = {s: [] for s in ("equal", "diag", "block")}
    for rep in range(reps):
        P, cs, _ = _big_cells(900 + rep, age_sd)
        sex = P.matrix(["sex"])[:, 0]; sex = sex - sex.mean()
        X = np.column_stack([np.ones(P.N_obs), P.centered("age"), sex])
        for s in out:
            Yb, _, _ = crossfit_cell_averages(P.Y, P.subject_id, cs.edges_per_cell, s, verbose=False)
            est, se, _ = fit_all_cells(Yb, X, P.subject_id, strict=False, verbose=False)
            out[s].append(est[:, 1:3] / se[:, 1:3])
    return {s: np.array(v) for s, v in out.items()}


def test_block_weights_calibrated_and_more_powerful_in_big_cells():
    pytest.importorskip("statsmodels")
    Z0 = _rates(0.0)
    for s, Z in Z0.items():
        rej = (np.abs(Z) > 1.96).mean(axis=(0, 1))                   # (age, sex), 72 tests each
        assert np.all(rej < 0.11), (s, rej)
    Z1 = _rates(0.0015)
    mz = {s: np.abs(Z[:, :, 0]).mean() for s, Z in Z1.items()}
    assert mz["block"] > 1.8 * mz["equal"], mz
    assert mz["block"] > mz["diag"], mz


def test_scripts_with_weighted_averages(tmp_path):
    pytest.importorskip("statsmodels")
    cfg = yaml.safe_load(open(ROOT / "examples" / "example_config.yaml"))
    ex = ROOT / "examples"
    cfg["parcellation"] = str(ex / cfg["parcellation"])
    for w in cfg["waves"]:
        w["features"], w["connectomes"] = str(ex / w["features"]), str(ex / w["connectomes"])
    cfg["model"].update(extra_covariates=["sex"], interactions=[], type="diag")
    cfg["inference"].update(focus="all", adjust_scope="per_covariate")
    cfg["output_dir"] = str(tmp_path / "out")
    cfg["cache"] = str(tmp_path / "cache")
    cfg["permutation"] = {"B": 3, "n_jobs": 1}
    p_eq = tmp_path / "eq.yaml"; yaml.safe_dump({**cfg, "lmm": {"strict": False}}, open(p_eq, "w"))
    p_bl = tmp_path / "bl.yaml"
    yaml.safe_dump({**cfg, "lmm": {"strict": False, "cell_average": "block"}}, open(p_bl, "w"))
    assert _script("prepare_data").main([str(p_eq)]) == 0
    lm = _script("cell_average_lmm")
    lm.main(str(p_eq)); lm.main(str(p_bl))
    out = tmp_path / "out"
    assert (out / "cell_average_lmm_block" / "cell_weights.csv").exists()
    assert list((tmp_path / "cache").glob("Ybar_block_k2_s0*"))                    # cached once
    res = _script("compare_runs").main([str(out / "cell_average_lmm"), str(out / "cell_average_lmm_block"),
                                        "--names", "equal", "block"])
    assert set(res["covariate"]) >= {"age", "sex"}
    s = _script("permutation_null").main([str(p_bl)])
    assert (out / "permutation_null_block" / "perm_summary.csv").exists() and set(s["method"]) == {"lmm", "change"}
    # the observed row equals the LMM table
    z = pd.read_csv(out / "permutation_null_block" / "perm_z.csv").query("method == 'lmm' and perm == 0")
    t = pd.read_csv(out / "cell_average_lmm_block" / "cells_age.csv")
    assert np.allclose(z.sort_values("cell")["z"], t["z"], rtol=1e-10)
