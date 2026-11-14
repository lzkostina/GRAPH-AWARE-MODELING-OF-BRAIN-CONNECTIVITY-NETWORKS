import numpy as np
import pandas as pd
import pytest

import graph_aware as G
from graph_aware.simulate import simulate_panel


@pytest.fixture(scope="module")
def sim():
    waves, regions, truth = simulate_panel(n_subjects=400, n_waves=3, p_missing_wave=0.2, seed=7)
    cs = G.build_cells_from_gordon(regions, waves[0]["connectomes"].shape[1])
    P = G.stack_waves(waves, time_invariant=["site_id_l", "sex"], verbose=False)
    return waves, regions, truth, cs, P


def _fit(cls, P, cs, **kw):
    sites, names = P.dummies("site_id_l")
    return cls(Y=P.Y, age=P.centered("age"), subject_id=P.subject_id,
               cell_id_of_edge=cs.cell_id_of_edge, edges_per_cell=cs.edges_per_cell,
               global_covariates=sites, global_covariate_names=names,
               verbose=False, **kw).fit()


def test_cells_partition(sim):
    _, regions, _, cs, _ = sim
    K = regions.NetworkNumber.nunique()
    assert cs.C == K * (K + 1) // 2
    assert np.array_equal(np.sort(np.concatenate(cs.edges_per_cell)), np.arange(cs.E))
    labels = G.cell_labels_from_gordon(regions, cs)
    assert len(labels) == cs.C


def test_stack_waves_alignment(sim):
    waves, _, _, _, P = sim
    # every stacked row equals the source row for that subject and wave
    for n in np.random.default_rng(0).choice(P.N_obs, 50, replace=False):
        t, s = P.wave[n], P.subjects[P.subject_id[n]]
        f = waves[t]["features"]
        i = np.flatnonzero(f["Subject"].values == s)[0]
        assert np.array_equal(P.Y[n], waves[t]["connectomes"][i])
    assert P.report["waves_per_subject"][1] == 0          # min_waves=2 enforced


def test_stack_waves_harmonizes_time_invariant():
    waves, _, _ = simulate_panel(n_subjects=50, n_waves=2, p_missing_wave=0, n_rois=8, n_systems=2)
    waves[1]["features"].loc[0, "site_id_l"] = "site99"   # a "mover"
    P = G.stack_waves(waves, time_invariant=["site_id_l"], verbose=False)
    assert P.report["harmonized"]["site_id_l"] == 1
    assert (P.covariates.groupby("Subject")["site_id_l"].nunique() == 1).all()


def test_stack_waves_rejects_misaligned():
    waves, _, _ = simulate_panel(n_subjects=30, n_waves=2, n_rois=8, n_systems=2)
    waves[1]["connectomes"] = waves[1]["connectomes"][:-1]
    with pytest.raises(ValueError):
        G.stack_waves(waves, verbose=False)


@pytest.mark.parametrize("cls", [G.GraphAwareRandomInterceptEM, G.GraphAwareBlockVEM])
def test_em_monotone(sim, cls):
    _, _, _, cs, P = sim
    m = _fit(cls, P, cs, max_iter=25, tol=0)
    ll = np.array([v for _, v in m.log_likelihood_history])
    assert np.all(np.diff(ll) > -1e-6 * np.abs(ll[1:]))


@pytest.mark.parametrize("cls", [G.GraphAwareRandomInterceptEM, G.GraphAwareBlockVEM])
def test_recovers_age_slopes(sim, cls):
    _, _, truth, cs, P = sim
    m = _fit(cls, P, cs)
    est, true = m.alpha[:, 1], truth["alpha"][:, 1]
    assert np.corrcoef(est, true)[0, 1] > 0.95
    assert abs(m.d - truth["d"]) / truth["d"] < 0.25
    diag = m.diagnostics(focus="age")
    nonnull = np.setdiff1d(np.arange(cs.C), truth["null_cells"])
    assert diag["focus_sig_adj"][nonnull].mean() > 0.5


def test_blockv_beats_diag_out_of_sample():
    waves, regions, _ = simulate_panel(n_subjects=600, n_waves=2, p_missing_wave=0, seed=11)
    cs = G.build_cells_from_gordon(regions, waves[0]["connectomes"].shape[1])
    P = G.stack_waves(waves, verbose=False)
    train = P.subject_id < 400
    age = P.centered()
    kw = dict(cell_id_of_edge=cs.cell_id_of_edge, edges_per_cell=cs.edges_per_cell, verbose=False)
    lls = []
    for cls in (G.GraphAwareRandomInterceptEM, G.GraphAwareBlockVEM):
        m = cls(Y=P.Y[train], age=age[train], subject_id=P.subject_id[train], **kw).fit()
        lls.append(m.predictive_log_likelihood(P.Y[~train], age[~train], P.subject_id[~train]))
    assert np.isfinite(lls).all() and lls[1] > lls[0]


def test_ols_clustered_wider_than_naive(sim):
    _, _, _, cs, P = sim
    X = np.column_stack([np.ones(P.N_obs), P.centered()])
    out = G.cell_wise_ols_with_se(P.Y, X, P.subject_id, cs.cell_id_of_edge)
    assert np.median(out["se_clust"][:, 1] / out["se_naive"][:, 1]) > 1.5


def test_bh_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.stats.multitest")
    p = np.random.default_rng(0).uniform(size=200) ** 2
    assert np.allclose(G.adjust_pvalues(p, "BH"), sm.multipletests(p, method="fdr_bh")[1])


def test_d_init_with_time_invariant_covariate():
    """With sex in X, per-subject OLS is unidentified; 'moments' init must not collapse."""
    waves, regions, truth = simulate_panel(n_subjects=300, n_waves=3, seed=2)
    P = G.stack_waves(waves, time_invariant=["sex"], verbose=False)
    cs = G.build_cells_from_gordon(regions, P.Y.shape[1])
    sex = P.matrix(["sex"]); sex -= sex.mean()
    m = G.GraphAwareBlockVEM(Y=P.Y, age=P.centered(), subject_id=P.subject_id,
                             cell_id_of_edge=cs.cell_id_of_edge, edges_per_cell=cs.edges_per_cell,
                             extra_covariates=sex, covariate_names=["sex"], verbose=False).fit()
    assert abs(m.d - truth["d"]) / truth["d"] < 0.25


def test_recovers_interaction():
    waves, regions, _ = simulate_panel(n_subjects=500, n_waves=3, seed=5)
    P = G.stack_waves(waves, time_invariant=["sex"], verbose=False)
    cs = G.build_cells_from_gordon(regions, P.Y.shape[1])
    age = P.centered("age")
    sex = P.matrix(["sex"])[:, 0]; sex -= sex.mean()
    beta_int = np.random.default_rng(0).normal(0, 0.002, cs.C)
    Y = P.Y.copy()
    for c, eidx in enumerate(cs.edges_per_cell):
        Y[:, eidx] += (beta_int[c] * age * sex)[:, None]
    m = G.GraphAwareBlockVEM(Y=Y, age=age, subject_id=P.subject_id,
                             cell_id_of_edge=cs.cell_id_of_edge, edges_per_cell=cs.edges_per_cell,
                             extra_covariates=sex, covariate_names=["sex"],
                             interaction_specs=[("age", "sex")], verbose=False).fit()
    assert m.covariate_names_full == ["intercept", "age", "sex", "age:sex"]
    assert np.corrcoef(m.alpha[:, 3], beta_int)[0, 1] > 0.95
    d = m.diagnostics(focus="age:sex")
    assert d["focus_name"] == "age:sex"


def test_script_parses_interactions():
    import importlib.util, pathlib
    spec = importlib.util.spec_from_file_location(
        "fit_model", pathlib.Path(__file__).parents[1] / "scripts" / "fit_model.py")
    fm = importlib.util.module_from_spec(spec); spec.loader.exec_module(fm)
    cfg = {"interactions": [["age", "g"], "g:sleep_hours"]}
    assert fm.parse_interactions(cfg, ["g", "sleep_hours"]) == [("age", "g"), ("g", "sleep_hours")]
    with pytest.raises(ValueError):
        fm.parse_interactions({"interactions": [["age", "site_id_l"]]}, ["g"])
    with pytest.raises(ValueError):
        fm.parse_interactions({"interactions": [["age", "g"], ["g", "age"]]}, ["g"])


def test_pooled_bh_matches_statsmodels_on_concatenation():
    sm = pytest.importorskip("statsmodels.stats.multitest")
    rng = np.random.default_rng(1)
    fam = {"age": rng.uniform(size=120) ** 4, "sex": rng.uniform(size=120), "age:sex": rng.uniform(size=120) ** 2}
    out = G.adjust_pvalues_pooled(fam, "BH")
    ref = sm.multipletests(np.concatenate(list(fam.values())), method="fdr_bh")[1]
    assert np.allclose(np.concatenate([out[k] for k in fam]), ref)
    # a family of one covariate is the per-covariate correction
    assert np.allclose(G.adjust_pvalues_pooled({"age": fam["age"]})["age"], G.adjust_pvalues(fam["age"]))


def test_script_global_scope(tmp_path):
    import importlib.util, pathlib, yaml
    root = pathlib.Path(__file__).parents[1]
    spec = importlib.util.spec_from_file_location("fit_model", root / "scripts" / "fit_model.py")
    fm = importlib.util.module_from_spec(spec); spec.loader.exec_module(fm)
    cfg = yaml.safe_load(open(root / "examples" / "example_config.yaml"))
    for w in cfg["waves"]:
        w["features"] = str(root / "examples" / w["features"])
        w["connectomes"] = str(root / "examples" / w["connectomes"])
    cfg["parcellation"] = str(root / "examples" / cfg["parcellation"])
    cfg["output_dir"] = str(tmp_path / "out")
    cfg["inference"].update(focus=["age", "sex"], adjust_scope="global", family=["age", "sex", "age:sex"])
    cfg_path = tmp_path / "cfg.yaml"; yaml.safe_dump(cfg, open(cfg_path, "w"))
    fm.main(str(cfg_path))
    t = pd.read_csv(tmp_path / "out" / "cells_age.csv")
    assert {"p_adj", "significant", "p_adj_within", "significant_within"} <= set(t.columns)
    assert np.allclose(t["p_adj_within"], G.adjust_pvalues(t["p"].to_numpy()))
    assert not np.allclose(t["p_adj"], t["p_adj_within"])         # global differs from within
    mt = pd.read_csv(tmp_path / "out" / "multiple_testing_summary.csv")
    assert set(mt["covariate"]) == {"age", "sex", "age:sex"}
    assert mt["in_global_family"].all()


# ── cross-validation ─────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def cv_sim():
    waves, regions, _ = simulate_panel(n_subjects=300, n_waves=3, p_missing_wave=0.2, seed=3)
    for w in waves:                                   # pairs of subjects share a family
        s = w["features"]["Subject"].str[4:].astype(int)
        w["features"]["rel_family_id"] = (s // 2).astype(float)
    P = G.stack_waves(waves, time_invariant=["site_id_l", "sex", "rel_family_id"], verbose=False)
    cs = G.build_cells_from_gordon(regions, P.Y.shape[1])
    return P, cs


@pytest.mark.parametrize("group_by,col", [("subject", None), ("family", "rel_family_id"),
                                          ("site", "site_id_l")])
def test_folds_partition_and_respect_groups(cv_sim, group_by, col):
    from graph_aware.cv import make_folds
    P, _ = cv_sim
    masks, _ = make_folds(P, group_by, n_splits=5)
    assert (np.sum(masks, axis=0) == 1).all()                       # each obs tested once
    for m in masks:                                                 # subjects never split
        assert not np.intersect1d(P.subject_id[m], P.subject_id[~m]).size
        if col:                                                     # nor families / sites
            g = P.covariates[col].astype(str).to_numpy(dtype=object)
            assert not np.intersect1d(g[m], g[~m]).size


def test_fold_inputs_use_train_only_and_unseen_site_is_average(cv_sim):
    from graph_aware.cv import fold_inputs
    P, _ = cv_sim
    site = P.covariates["site_id_l"].astype(str).to_numpy(dtype=object)
    train = site != "site01"
    inp = fold_inputs(P, {"extra_covariates": ["meanFD"], "global_categorical": ["site_id_l"]}, train)
    assert abs(inp["age"][train].mean()) < 1e-10 and abs(inp["extra"][train].mean()) < 1e-10
    assert np.allclose(inp["Zg"][train].mean(axis=0), 0)
    assert np.all(inp["Zg"][~train] == 0)                            # held-out site -> average
    assert not any("site01" in n for n in inp["g_names"])


def test_predict_mean_with_interactions(cv_sim):
    P, cs = cv_sim
    age = P.centered(); sex = P.matrix(["sex"]); sex -= sex.mean()
    m = G.GraphAwareRandomInterceptEM(Y=P.Y, age=age, subject_id=P.subject_id,
                                      cell_id_of_edge=cs.cell_id_of_edge, edges_per_cell=cs.edges_per_cell,
                                      extra_covariates=sex, covariate_names=["sex"],
                                      interaction_specs=[("age", "sex")], verbose=False).fit()
    mu = m.predict_mean(age, sex)
    X = m.X
    c, eidx = 3, cs.edges_per_cell[3]
    assert np.allclose(mu[:, eidx], (X @ m.alpha[c])[:, None] + m.eta[eidx][None, :])


def test_cross_validate_metrics(cv_sim):
    from graph_aware.cv import cross_validate
    P, cs = cv_sim
    mcfg = {"extra_covariates": ["sex", "meanFD"], "global_categorical": ["site_id_l"]}
    r = cross_validate(P, cs, mcfg, interaction_specs=[("age", "sex")], group_by="family",
                       n_splits=4, verbose=False)
    s = r["summary"].set_index("model")
    assert (s["r2_pooled"] > 0).all()
    assert np.isnan(s.loc["ols", "pll_per_obs_mean"])
    assert s.loc["blockv", "pll_per_obs_mean"] > s.loc["diag", "pll_per_obs_mean"]
    assert len(r["folds"]) == 3 * 4 and len(r["cells"]) == 3 * cs.C