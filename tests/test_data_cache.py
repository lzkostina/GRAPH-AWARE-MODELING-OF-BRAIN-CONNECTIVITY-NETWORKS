"""Phase 0: the shared data cache must reproduce the raw-path results exactly."""
import importlib.util
import json
import pathlib

import numpy as np
import pandas as pd
import pytest
import yaml

import graph_aware as G
from graph_aware import data as D
from graph_aware.lmm import cell_means
from graph_aware.simulate import simulate_panel

ROOT = pathlib.Path(__file__).parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def _write_inputs(tmp, numeric_ids=False, seed=11):
    """Simulated waves written to disk in the real-data layout + a config."""
    waves, regions, _ = simulate_panel(n_subjects=120, n_waves=3, n_rois=16, n_systems=4,
                                       p_missing_wave=0.3, seed=seed)
    d = tmp / "data"; d.mkdir()
    cfg = {"parcellation": "data/parc.csv", "subject_col": "Subject", "min_waves": 2,
           "time_invariant": ["site_id_l", "sex"], "waves": [],
           "model": {"type": "diag", "age_col": "age", "extra_covariates": ["sex", "meanFD"],
                     "interactions": [["age", "sex"]], "global_categorical": ["site_id_l"],
                     "max_iter": 30, "tol": 1e-6},
           "inference": {"focus": ["age", "sex", "age:sex"], "adjust_method": "BH", "alpha": 0.05},
           "within_between": {"form": "mundlak", "lmm": True},
           "lmm": {"strict": False},
           "cv": {"models": ["ols", "diag"], "group_by": "subject", "n_splits": 3},
           "output_dir": "out"}
    regions.to_csv(d / "parc.csv", index=False)
    for t, w in enumerate(waves):
        f = w["features"].copy()
        if numeric_ids:                       # zero-padded numeric IDs must survive the CSV
            f["Subject"] = f["Subject"].str.replace("SUBJ", "00")
        f.to_csv(d / f"feat{t}.csv", index=False)
        np.save(d / f"conn{t}.npy", w["connectomes"])
        cfg["waves"].append({"name": f"w{t}", "features": f"data/feat{t}.csv", "connectomes": f"data/conn{t}.npy"})
    return cfg


def _cfg_file(tmp, cfg, name, **over):
    c = json.loads(json.dumps(cfg)); c.update(over)
    p = tmp / name; yaml.safe_dump(c, open(p, "w"))
    return p


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cache")
    cfg = _write_inputs(tmp)
    raw_cfg = _cfg_file(tmp, cfg, "raw.yaml", output_dir="out_raw")
    cache_cfg = _cfg_file(tmp, cfg, "cached.yaml", output_dir="out_cache", cache="cache")
    assert _script("prepare_data").main([str(cache_cfg)]) == 0
    return tmp, cfg, raw_cfg, cache_cfg


def test_cache_contents_match_raw_panel(setup):
    tmp, _, raw_cfg, cache_cfg = setup
    raw = D.load_raw(D.read_config(raw_cfg), verbose=False)
    C = D.load_cache(tmp / "cache", cfg=D.read_config(cache_cfg), verbose=False)
    assert isinstance(C.panel.Y, np.memmap) and C.panel.Y.dtype == np.float64
    assert np.array_equal(C.panel.Y, raw.panel.Y)
    for a in ("subject_id", "wave", "subjects"):
        assert np.array_equal(getattr(C.panel, a), getattr(raw.panel, a)), a
    assert C.panel.wave_names == raw.panel.wave_names
    pd.testing.assert_frame_equal(C.panel.covariates.drop(columns=list(D.SPLIT_COLS)),
                                  raw.panel.covariates, check_dtype=False, check_exact=True)
    assert np.array_equal(C.Ybar, cell_means(raw.panel.Y, raw.cells.edges_per_cell))   # bitwise
    assert np.array_equal(C.cells.cell_id_of_edge, raw.cells.cell_id_of_edge)
    assert all(np.array_equal(a, b) for a, b in zip(C.cells.edges_per_cell, raw.cells.edges_per_cell))
    assert C.labels == raw.labels


def test_age_split(setup):
    tmp, *_ = setup
    cov = D.load_cache(tmp / "cache", verbose=False).panel.covariates
    g = cov.groupby("Subject")
    assert (g["age_between"].nunique() == 1).all()                   # constant within child
    assert np.allclose(g["age_within"].sum(), 0, atol=1e-9)          # deviations sum to 0
    assert np.allclose(cov["age_between"] + cov["age_within"], cov["age"])
    assert (g.size() >= 2).all()                                     # computed after min_waves


@pytest.mark.parametrize("script", ["fit_model", "cell_average_lmm", "within_between", "cross_validate"])
def test_scripts_identical_from_cache(setup, script):
    pytest.importorskip("statsmodels")
    tmp, _, raw_cfg, cache_cfg = setup
    _script(script).main(str(raw_cfg))
    _script(script).main(str(cache_cfg))
    A, B = tmp / "out_raw", tmp / "out_cache"
    files = sorted(p.relative_to(A) for p in A.rglob("*.csv"))
    assert files
    for f in files:
        a, b = pd.read_csv(A / f), pd.read_csv(B / f)
        a, b = a.drop(columns=["fit_seconds"], errors="ignore"), b.drop(columns=["fit_seconds"], errors="ignore")
        pd.testing.assert_frame_equal(a, b, check_exact=True, obj=str(f))
    for f in A.rglob("fit_summary.json"):
        ja, jb = json.load(open(f)), json.load(open(B / f.relative_to(A)))
        assert ja.pop("data")["source"] == "raw" and jb.pop("data")["source"] == "cache"
        assert ja == jb
    man = json.load(open(B / "data_manifest.json"))
    assert man["source"]["source"] == "cache" and man["fingerprint"]
    assert (B / "config_used.yaml").exists()


def test_lmm_never_reads_edges(setup):
    pytest.importorskip("statsmodels")
    tmp, _, _, cache_cfg = setup
    cfg = D.read_config(cache_cfg)
    data = D.load_data(cfg, verbose=False)
    data.panel.Y = None                    # any access to edge data would fail
    cfg["output_dir"] = tmp / "out_noY"
    _script("cell_average_lmm").run(cfg, data)
    assert (tmp / "out_noY" / "cell_average_lmm" / "cells_age.csv").exists()


def test_stale_cache_is_refused(setup):
    tmp, cfg, _, _ = setup
    bad = D.read_config(_cfg_file(tmp, cfg, "bad.yaml", cache="cache", min_waves=3))
    with pytest.raises(RuntimeError, match="min_waves"):
        D.load_cache(tmp / "cache", cfg=bad, verbose=False)


def test_changed_input_is_refused(tmp_path):
    cfg = _write_inputs(tmp_path, seed=5)
    p = _cfg_file(tmp_path, cfg, "c.yaml", cache="cache")
    D.prepare_cache(D.read_config(p), tmp_path / "cache", verbose=False)
    f = tmp_path / "data" / "feat1.csv"
    df = pd.read_csv(f); df.loc[0, "meanFD"] += 0.01; df.to_csv(f, index=False)
    with pytest.raises(RuntimeError, match="w1/features"):
        D.load_data(D.read_config(p), verbose=False)
    assert _script("prepare_data").main([str(p), "--check"]) == 1
    assert _script("prepare_data").main([str(p), "--overwrite"]) == 0
    D.load_data(D.read_config(p), verbose=False)


def test_numeric_subject_ids_and_moved_cache(tmp_path):
    cfg = _write_inputs(tmp_path, numeric_ids=True, seed=6)
    p = _cfg_file(tmp_path, cfg, "c.yaml", cache="cache")
    assert _script("prepare_data").main([str(p)]) == 0
    raw = D.load_raw(D.read_config(_cfg_file(tmp_path, cfg, "r.yaml")), verbose=False)
    # cache moved elsewhere, raw files absent (cluster): still loads, still identical
    moved = tmp_path / "elsewhere"; moved.mkdir()
    (tmp_path / "cache").rename(moved / "cache")
    for f in (tmp_path / "data").iterdir():
        f.unlink()
    C = D.load_data(D.read_config(_cfg_file(tmp_path, cfg, "m.yaml", cache=str(moved / "cache"))),
                    verbose=False)
    assert np.array_equal(C.panel.subjects, raw.panel.subjects)
    assert np.array_equal(C.panel.Y, raw.panel.Y)


def test_missing_cache_message(tmp_path):
    cfg = _write_inputs(tmp_path, seed=8)
    p = _cfg_file(tmp_path, cfg, "c.yaml", cache="cache")
    with pytest.raises(SystemExit, match="prepare_data.py"):
        D.load_data(D.read_config(p), verbose=False)


def test_stack_waves_chunk_boundaries(monkeypatch):
    """Chunked copying (used for multi-GB waves) must equal a one-shot copy."""
    import graph_aware.panel as panel_mod
    waves, _, _ = simulate_panel(n_subjects=50, n_waves=3, p_missing_wave=0.3, seed=2)
    ref = G.stack_waves(waves, verbose=False)
    for chunk in (1, 7, 49, 1000):
        monkeypatch.setattr(panel_mod, "_CHUNK", chunk)
        assert np.array_equal(G.stack_waves(waves, verbose=False).Y, ref.Y), chunk
