import importlib.util
import pathlib

import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip("statsmodels")

import graph_aware as G
from graph_aware.lmm import (build_exog, cell_means, fit_all_cells, fit_one_cell,
                            wald_table, wald_table_global)
from graph_aware.simulate import simulate_panel

ROOT = pathlib.Path(__file__).parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def fitted():
    waves, regions, truth = simulate_panel(n_subjects=300, n_waves=3, n_rois=24, n_systems=4, seed=4)
    P = G.stack_waves(waves, time_invariant=["site_id_l", "sex"], verbose=False)
    cs = G.build_cells_from_gordon(regions, P.Y.shape[1])
    age = P.centered(); sex = P.matrix(["sex"])[:, 0]; sex -= sex.mean()
    X = np.column_stack([np.ones(P.N_obs), age, sex, age * sex])
    x_names = ["intercept", "age", "sex", "age:sex"]
    S, _ = P.dummies("site_id_l"); Z = S - S.mean(0)
    est, se, info = fit_all_cells(cell_means(P.Y, cs.edges_per_cell), build_exog(X, Z),
                                  P.subject_id, verbose=False)
    ga = G.GraphAwareBlockVEM(Y=P.Y, age=age, subject_id=P.subject_id, cell_id_of_edge=cs.cell_id_of_edge,
                              edges_per_cell=cs.edges_per_cell, extra_covariates=sex, covariate_names=["sex"],
                              interaction_specs=[("age", "sex")], global_covariates=Z, verbose=False).fit()
    return dict(P=P, cs=cs, truth=truth, est=est, se=se, info=info, x_names=x_names, ga=ga)


def test_lmm_agrees_with_graph_aware_and_truth(fitted):
    est, ga, truth = fitted["est"], fitted["ga"], fitted["truth"]
    assert fitted["info"]["converged"].all()
    assert np.corrcoef(est[:, 1], ga.alpha[:, 1])[0, 1] > 0.98
    assert np.corrcoef(est[:, 1], truth["alpha"][:, 1])[0, 1] > 0.95


def test_wald_tables(fitted):
    est, se, x = fitted["est"], fitted["se"], fitted["x_names"]
    t = wald_table(est, se, x, "age")
    assert np.allclose(t["p_adj"], G.adjust_pvalues(t["p"].to_numpy()))
    glob = wald_table_global(est, se, x)                              # family = all but intercept
    assert list(glob) == ["age", "sex", "age:sex"]
    pooled = G.adjust_pvalues(np.concatenate([glob[f]["p"].to_numpy() for f in glob]))
    assert np.allclose(np.concatenate([glob[f]["p_adj"].to_numpy() for f in glob]), pooled)
    assert np.allclose(glob["age"]["p_adj_within"], t["p_adj"])
    one = wald_table_global(est, se, x, family=["age"])
    assert np.allclose(one["age"]["p_adj"], t["p_adj"])


def test_unfitted_cells_left_out(fitted):
    est, se = fitted["est"].copy(), fitted["se"].copy()
    est[0] = np.nan; se[0] = np.nan
    glob = wald_table_global(est, se, fitted["x_names"])
    assert np.isnan(glob["age"]["p_adj"].iloc[0]) and np.isfinite(glob["age"]["p_adj"].iloc[1:]).all()


def test_fit_one_cell_nonstrict_runs(fitted):
    P, cs = fitted["P"], fitted["cs"]
    X = np.column_stack([np.ones(P.N_obs), P.centered()])
    f = fit_one_cell(cell_means(P.Y, cs.edges_per_cell)[:, 0], X, P.subject_id, strict=False)
    assert f["method"] == "bfgs" and np.isfinite(f["params"]).all()


@pytest.fixture(scope="module")
def null_panel(tmp_path_factory):
    """Files + config for a panel with NO between-only age effect (seed where the
    graph-aware contextual test flags every cell)."""
    d = tmp_path_factory.mktemp("wb")
    waves, regions, _ = simulate_panel(n_subjects=400, n_waves=3, n_rois=24, n_systems=4,
                                       p_missing_wave=0.2, age_effect_sd=0.003, seed=26)
    regions.to_csv(d / "parcellation.csv", index=False)
    cfg = {"parcellation": "parcellation.csv", "waves": [], "min_waves": 2,
           "time_invariant": ["site_id_l", "sex"],
           "model": {"extra_covariates": ["sex", "meanFD"], "global_categorical": ["site_id_l"],
                     "tol": 1e-8, "max_iter": 200},
           "inference": {"focus": ["age"]}, "within_between": {"form": "mundlak", "lmm": True},
           "output_dir": "results"}
    for t, w in enumerate(waves):
        w["features"].to_csv(d / f"f{t}.csv", index=False); np.save(d / f"c{t}.npy", w["connectomes"])
        cfg["waves"].append({"name": f"w{t}", "features": f"f{t}.csv", "connectomes": f"c{t}.npy"})
    yaml.safe_dump(cfg, open(d / "config.yaml", "w"))
    return d


def test_within_between_mundlak_lmm_calibrated(null_panel):
    _script("within_between").main(str(null_panel / "config.yaml"))
    res = null_panel / "results" / "within_between_mundlak"
    lmm = pd.read_csv(res / "cell_average_lmm" / "cells_age_between.csv")
    assert lmm["significant"].sum() == 0                   # null: no contextual effect
    assert (res / "cells_age_between.csv").exists()        # graph-aware version written too


def test_cell_average_lmm_script_global(null_panel, tmp_path):
    cfg = yaml.safe_load(open(null_panel / "config.yaml"))
    cfg["parcellation"] = str(null_panel / "parcellation.csv")
    for w in cfg["waves"]:
        w["features"] = str(null_panel / w["features"]); w["connectomes"] = str(null_panel / w["connectomes"])
    cfg["output_dir"] = str(tmp_path / "out")
    cfg["inference"] = {"focus": ["age", "sex"], "adjust_scope": "global", "family": "all"}
    cfg["lmm"] = {"strict": False}
    p = tmp_path / "cfg.yaml"; yaml.safe_dump(cfg, open(p, "w"))
    _script("cell_average_lmm").main(str(p))
    t = pd.read_csv(tmp_path / "out" / "cell_average_lmm" / "cells_age.csv")
    assert {"p_adj", "significant", "p_adj_within", "significant_within"} <= set(t.columns)
    s = pd.read_csv(tmp_path / "out" / "cell_average_lmm" / "multiple_testing_summary.csv")
    assert set(s["covariate"]) == {"age", "sex", "meanFD"}


def test_fit_is_scale_invariant_no_spurious_boundary(fitted):
    """statsmodels' boundary check uses an absolute 0.01 threshold on tau^2;
    the fit must not depend on the units of y."""
    P, cs = fitted["P"], fitted["cs"]
    X = np.column_stack([np.ones(P.N_obs), P.centered()])
    y = cell_means(P.Y, cs.edges_per_cell)[:, 1]
    a, b = fit_one_cell(y, X, P.subject_id), fit_one_cell(y * 1e-2, X, P.subject_id)
    assert a["status"] == b["status"] == "ok"
    assert np.allclose(b["params"], a["params"] * 1e-2) and np.allclose(b["bse"], a["bse"] * 1e-2)
    assert np.isclose(b["var_subject"], a["var_subject"] * 1e-4)
