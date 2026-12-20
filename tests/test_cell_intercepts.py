"""Phase 3: subject x cell random intercepts. Synthetic validation."""
import importlib.util
import json
import pathlib

import numpy as np
import pandas as pd
import pytest
import yaml

import graph_aware as G
from graph_aware.simulate import simulate_panel

ROOT = pathlib.Path(__file__).parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def _fit(cls, seed=3, n=300, d=0.0, d_cell=0.01, age_sd=0.002, sex_sd=0.0, tol=1e-9, **sim):
    w, reg, truth = simulate_panel(n_subjects=n, n_waves=3, n_rois=16, n_systems=4, p_missing_wave=0.2,
                                   d=d, d_cell=d_cell, age_effect_sd=age_sd, sex_effect_sd=sex_sd,
                                   seed=seed, **sim)
    P = G.stack_waves(w, time_invariant=["site_id_l", "sex"], verbose=False)
    cs = G.build_cells_from_gordon(reg, P.Y.shape[1])
    sex = P.matrix(["sex"])[:, 0]; sex = sex - sex.mean()
    m = cls(Y=P.Y, age=P.centered("age"), subject_id=P.subject_id, cell_id_of_edge=cs.cell_id_of_edge,
            edges_per_cell=cs.edges_per_cell, extra_covariates=sex[:, None], covariate_names=["sex"],
            max_iter=500, tol=tol, verbose=False).fit()
    return m, truth, P, cs


@pytest.mark.parametrize("cls", [G.GraphAwareCellInterceptEM, G.GraphAwareBlockVCellInterceptEM])
def test_em_monotone(cls):
    m, *_ = _fit(cls, d_cell=np.linspace(0.002, 0.02, 10))
    ll = [x for _, x in m.log_likelihood_history]
    assert all(b >= a - 1e-9 * abs(a) for a, b in zip(ll, ll[1:]))


def test_blockv_cell_recovers_cell_variances_and_effects():
    true_d = np.linspace(0.002, 0.02, 10)
    m, truth, *_ = _fit(G.GraphAwareBlockVCellInterceptEM, n=600, d_cell=true_d)
    assert np.corrcoef(m.d, true_d)[0, 1] > 0.9
    assert np.median(np.abs(m.d / true_d - 1)) < 0.2      # one-edge cells with small d_c are noisy
    dg = m.diagnostics(focus="age", se_type="model")
    assert np.all(np.abs(dg["focus_alpha"] - truth["alpha"][:, 1]) < 4 * dg["focus_se"])


def test_alpha_is_gls_on_weighted_cell_average_and_ses_match_dense():
    """The closed-form inference rests on this: at convergence alpha_c is the GLS
    fit to the V_c^-1-weighted cell average with covariance I/w_c + d_c 11'."""
    m, _, P, cs = _fit(G.GraphAwareBlockVCellInterceptEM, tol=1e-12)
    se_model, se_cl = m._cell_se("model"), m._cell_se("clustered")
    X, sid = m.X, m.subject_id
    for c in (0, 4, 9):
        eidx = cs.edges_per_cell[c]
        w, ws = m._cell_weights(c, eidx)
        ybar = (m.Y[:, eidx] - m.eta[eidx][None, :]) @ w / ws
        A = np.zeros((m.p, m.p)); bvec = np.zeros(m.p); groups = []
        for s in range(m.N_subjects):
            o = np.flatnonzero(sid == s)
            Si = np.linalg.inv(np.eye(len(o)) / ws + m.d[c])
            A += X[o].T @ Si @ X[o]; bvec += X[o].T @ Si @ ybar[o]; groups.append((o, Si))
        gls = np.linalg.solve(A, bvec)
        assert np.allclose(m.alpha[c], gls, rtol=1e-5, atol=1e-9)
        Ainv = np.linalg.inv(A)
        assert np.allclose(se_model[c], np.sqrt(np.diag(Ainv)), rtol=1e-8)
        meat = sum(np.outer(X[o].T @ Si @ (ybar[o] - X[o] @ m.alpha[c]), X[o].T @ Si @ (ybar[o] - X[o] @ m.alpha[c]))
                   for o, Si in groups)
        assert np.allclose(se_cl[c], np.sqrt(np.diag(Ainv @ meat @ Ainv)), rtol=1e-8)


def test_null_calibration_age_and_sex():
    """No age or sex effect, subject x cell effects present: the shared-intercept
    model over-rejects sex; subject x cell intercepts do not."""
    rej = {"blockv": [], "blockv_cell": [], "blockv_cell_model": []}
    for rep in range(20):
        for name, cls in [("blockv", G.GraphAwareBlockVEM), ("blockv_cell", G.GraphAwareBlockVCellInterceptEM)]:
            m, *_ = _fit(cls, seed=100 + rep, d=0.002, age_sd=0.0, tol=1e-8)
            rej[name].append(np.abs(m.diagnostics(focus="age")["alpha_z"][:, 1:3]) > 1.96)
            if name == "blockv_cell":
                rej["blockv_cell_model"].append(
                    np.abs(m.diagnostics(focus="age", se_type="model")["alpha_z"][:, 1:3]) > 1.96)
    rate = {k: np.concatenate(v).mean(axis=0) for k, v in rej.items()}      # (age, sex), 200 tests each
    for k in ("blockv_cell", "blockv_cell_model"):
        assert np.all(rate[k] < 0.09), (k, rate[k])
    assert rate["blockv"][1] > rate["blockv_cell"][1], rate                 # sex: shared intercept worse


def test_fit_model_switch_and_outputs(tmp_path):
    cfg = yaml.safe_load(open(ROOT / "examples" / "example_config.yaml"))
    ex = ROOT / "examples"
    cfg["parcellation"] = str(ex / cfg["parcellation"])
    for w in cfg["waves"]:
        w["features"], w["connectomes"] = str(ex / w["features"]), str(ex / w["connectomes"])
    cfg["model"].update(type="blockv", random_effects="subject_cell", max_iter=30)
    cfg["inference"].update(focus=["age", "sex"], se_type="model")
    cfg["output_dir"] = str(tmp_path / "out")
    p = tmp_path / "cfg.yaml"; yaml.safe_dump(cfg, open(p, "w"))
    _script("fit_model").main(str(p))
    out = tmp_path / "out"
    s = json.load(open(out / "fit_summary.json"))
    assert s["model"] == "GraphAwareBlockVCellInterceptEM" and len(s["d"]) == 10
    v = pd.read_csv(out / "cell_variances.csv")
    assert len(v) == 10 and (v["d_c"] > 0).all()
    assert "far too small" in (out / "WARNING_inference.txt").read_text()          # block V + cell: warned
    cfg["model"].update(type="diag"); cfg["output_dir"] = str(tmp_path / "out_diag")
    yaml.safe_dump(cfg, open(p, "w"))
    _script("fit_model").main(str(p))
    assert not (tmp_path / "out_diag" / "WARNING_inference.txt").exists()          # diag + cell: calibrated
    with pytest.raises(ValueError):
        G.model_class({"type": "blockv", "random_effects": "subject_edge"})


def test_inference_warnings():
    import warnings as W
    from graph_aware.cell_intercepts import UnreliableInferenceWarning
    for mcfg, bad in [({}, True), ({"type": "diag"}, True),
                      ({"type": "blockv", "random_effects": "subject_cell"}, True),
                      ({"type": "diag", "random_effects": "subject_cell"}, False)]:
        with W.catch_warnings(record=True) as rec:
            W.simplefilter("always")
            G.model_class(mcfg)
        got = [r for r in rec if issubclass(r.category, UnreliableInferenceWarning)]
        assert bool(got) == bad, mcfg
        assert (G.inference_warning(mcfg) is not None) == bad
        if bad:
            assert "cell_average_lmm.py" in str(got[0].message)
