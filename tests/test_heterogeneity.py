"""Within-cell heterogeneity of the age effect (graph_aware.heterogeneity)."""
import importlib.util
import pathlib

import numpy as np
import pandas as pd
import pytest
import yaml

import graph_aware as G
from graph_aware import heterogeneity as H
from graph_aware.lmm import cell_means
from graph_aware.models import build_design_matrix
from graph_aware.permutation import change_z
from graph_aware.simulate import simulate_panel

ROOT = pathlib.Path(__file__).parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def _panel(seed, age_sd=0.0, edge_sd=0.0, waves=2, p_miss=0.0, n_null=None):
    w, reg, truth = simulate_panel(n_subjects=300, n_waves=waves, n_rois=48, n_systems=6,
                                   p_missing_wave=p_miss, d=0.01, d_cell=0.005, within_cell_corr=0.3,
                                   v_spread=0.5, age_effect_sd=age_sd,
                                   n_null_cells=n_null if n_null is not None else (0 if age_sd else None),
                                   edge_age_sd=edge_sd, seed=seed)
    P = G.stack_waves(w, time_invariant=["site_id_l", "sex"], verbose=False)
    return P, G.build_cells_from_gordon(reg, P.Y.shape[1]), truth


def _run(P, cs, B=100, seed=0, extra=None, names=()):
    return H.permutation_stats(P.Y, P.centered("age"), extra, list(names), [], P.subject_id, P.wave,
                               cs.edges_per_cell, B=B, seed=seed, chunk_edges=300, verbose=False)


@pytest.mark.parametrize("waves,p_miss", [(2, 0.0), (3, 0.2)])
def test_slopes_match_the_change_referee(waves, p_miss):
    P, cs, _ = _panel(1, age_sd=0.002, waves=waves, p_miss=p_miss)
    fd = P.matrix(["meanFD"]); fd = fd - fd.mean(axis=0)
    st, edges = _run(P, cs, B=2, extra=fd, names=["meanFD"])
    assert st["kind"] == ("change" if waves == 2 else "within")
    X, names = build_design_matrix(P.centered("age"), fd, ["meanFD"])
    # cell-mean test = change_z on cell means; edge z = change_z on each edge
    z_cell, _ = change_z(cell_means(P.Y, cs.edges_per_cell), X, P.subject_id, P.wave, names.index("age"))
    assert np.allclose(st["mean"][0], z_cell, rtol=1e-8)
    z_edge, _ = change_z(P.Y, X, P.subject_id, P.wave, names.index("age"))
    assert np.allclose(edges["z"], z_edge, rtol=1e-8)
    assert np.allclose(st["slope"][0], [edges["slope"][e].mean() for e in cs.edges_per_cell])


def _rejections(reps, **kw):
    rej = {s: [] for s in H.STATS}
    for rep in range(reps):
        P, cs, _ = _panel(500 + rep, **kw)
        cell, summ = H.summarize(_run(P, cs, seed=rep)[0])
        for s in H.STATS:
            p = cell[f"p_{s}"]
            rej[s] += list(p[np.isfinite(p)] < 0.05)
        assert all(abs(summ[f"null_reject_{s}"] - 0.05) < 0.02 for s in H.STATS), summ
    return {s: float(np.mean(v)) for s, v in rej.items()}


def test_null_calibrated():
    r = _rejections(8)
    assert all(0.02 < v < 0.09 for v in r.values()), r


def test_spread_test_holds_with_a_common_age_effect():
    r = _rejections(6, age_sd=0.002)                       # every cell has a (common) age effect
    assert r["mean"] > 0.5 and 0.02 < r["spread"] < 0.09, r


def test_finds_opposite_sign_edges_and_recovers_tau():
    sd = np.where(np.arange(21) % 2 == 0, 0.0015, 0.0)        # even cells: edges differ, mean 0
    P, cs, truth = _panel(7, edge_sd=sd, n_null=21)
    cell, summ = H.summarize(_run(P, cs, B=200)[0])
    het = (np.arange(cs.C) % 2 == 0) & (np.array([len(e) for e in cs.edges_per_cell]) > 5)
    assert cell["sig_spread"][het].all() and cell["sig_any"][het].all()
    assert cell["sig_mean"][het].mean() < 0.2                # the cell mean misses them
    assert np.median(cell["tau"][het]) == pytest.approx(0.0015, rel=0.2)
    assert np.median(cell["tau"][~het & np.isfinite(cell["tau"])]) < 0.0004


def test_script(tmp_path):
    cfg = yaml.safe_load(open(ROOT / "examples" / "example_config.yaml"))
    ex = ROOT / "examples"
    cfg["parcellation"] = str(ex / cfg["parcellation"])
    for w in cfg["waves"]:
        w["features"], w["connectomes"] = str(ex / w["features"]), str(ex / w["connectomes"])
    cfg["model"].update(extra_covariates=["sex"], interactions=[["age", "sex"]], type="diag")
    cfg["output_dir"], cfg["cache"] = str(tmp_path / "out"), str(tmp_path / "cache")
    cfg["heterogeneity"] = {"B": 20, "chunk_edges": 50}
    p = tmp_path / "c.yaml"; yaml.safe_dump(cfg, open(p, "w"))
    assert _script("prepare_data").main([str(p)]) == 0
    summ = _script("cell_heterogeneity").main([str(p)])
    out = tmp_path / "out" / "cell_heterogeneity"
    cells = pd.read_csv(out / "cells.csv")
    assert {"p_mean", "p_spread", "p_any", "tau", "share_same_sign"} <= set(cells.columns)
    edges = pd.read_csv(out / "edges.csv.gz")
    assert len(edges) == cells["n_edges"].sum() and edges["z"].notna().all()
    assert np.load(out / "perm_stats.npz")["spread"].shape[0] == 21
    assert summ["B"] == 20
