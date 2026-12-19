"""Benchmark: cell-averaged LMM with a subject random intercept (graphaware.lmm).

    python scripts/cell_average_lmm.py config.yaml

Same config as fit_model.py: the same design (centered age, extra covariates,
interactions); site dummies get cell-specific effects. Multiple testing
follows inference.adjust_scope / family:
  per_covariate  correction over the cells of each covariate
  global         one correction over all cells x covariates in `family`
Writes cells_<covariate>.csv (same columns as fit_model.py),
multiple_testing_summary.csv and lmm_fit_info.csv to <output_dir>/cell_average_lmm/.

Optional config block:
  lmm:
    strict: true    # false: keep the first optimizer's fit even with convergence warnings (faster)
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import graph_aware as G
from graph_aware import data as D
from graph_aware.cv import fold_inputs
from graph_aware.lmm import (build_exog, fit_all_cells, summarize_tables,
                            wald_table, wald_table_global)
from graph_aware.models import build_design_matrix

_spec = importlib.util.spec_from_file_location("fit_model", Path(__file__).with_name("fit_model.py"))
fm = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(fm)


def main(config_path=None):
    cfg = fm.load_config(config_path)
    return run(cfg, D.load_data(cfg))


def run(cfg, data):
    """Fit the cell-averaged LMM on a loaded dataset. With `lmm.cell_average:
    equal` (default) it needs only the cell means (data.Ybar), so with a cache
    the edge-level connectomes are never read; `diag` / `block` use
    cross-fitted precision-weighted averages (graph_aware.weights), computed
    once and cached."""
    ca = D.cell_average_settings(cfg)
    out = Path(cfg["output_dir"]) / ("cell_average_lmm" if ca["scheme"] == "equal"
                                     else f"cell_average_lmm_{ca['scheme']}")
    out.mkdir(parents=True, exist_ok=True)
    P, cs, labels = data.panel, data.cells, data.labels

    mcfg = cfg.get("model", {})
    inter = fm.parse_interactions(mcfg, mcfg.get("extra_covariates", []) or [])
    inp = fold_inputs(P, mcfg, np.ones(P.N_obs, bool))           # full-sample centering
    X, x_names = build_design_matrix(inp["age"], inp["extra"], inp["extra_cols"], inter)
    exog = build_exog(X, inp["Zg"])
    print(f"Cell-averaged LMM: {cs.C} cells, {P.N_subjects} subjects, {P.N_obs} observations, "
          f"{X.shape[1]} covariates + {exog.shape[1] - X.shape[1]} site columns")

    strict = (cfg.get("lmm", {}) or {}).get("strict", True)
    Ybar = data.cell_averages(**ca)
    if ca["scheme"] != "equal":
        winfo = data.cell_average_info(**ca)
        winfo.assign(system_a=[a for a, _ in labels], system_b=[b for _, b in labels]).to_csv(
            out / "cell_weights.csv", index=False)
        print(f"  {ca['scheme']} weights: effective edges per cell median "
              f"{winfo['eff_edges'].median():.0f} (cells median {winfo['n_edges'].median():.0f} edges)"
              + (f"; shrinkage lambda median {winfo['lambda'].median():.2f}" if ca['scheme'] == 'block' else ""))
    est, se, info = fit_all_cells(Ybar, exog, P.subject_id, strict=strict)
    info.insert(1, "n_edges", [len(e) for e in cs.edges_per_cell])
    info.to_csv(out / "lmm_fit_info.csv", index=False)
    nb, nw = int((info["status"] == "boundary").sum()), int((info["status"] == "warning").sum())
    if nb:
        print(f"  NOTE: {nb} cells with subject variance at the boundary (~0); estimates are valid")
    if nw:
        print(f"  WARNING: {nw} cells did not converge cleanly (see lmm_fit_info.csv)")

    p = X.shape[1]
    est, se = est[:, :p], se[:, :p]
    icfg = cfg.get("inference", {}) or {}
    method, alpha = icfg.get("adjust_method", "BH"), icfg.get("alpha", 0.05)
    scope = icfg.get("adjust_scope", "per_covariate")
    covs = x_names[1:]

    def names_of(spec):
        if spec == "all":
            return list(covs)
        lst = [":".join(f) if isinstance(f, (list, tuple)) else str(f) for f in spec]
        bad = [f for f in lst if f not in covs]
        if bad:
            raise ValueError(f"unknown covariates {bad}; available: {covs}")
        return lst

    focus = names_of(icfg.get("focus", ["age"]))
    if scope == "global":
        tables = wald_table_global(est, se, x_names, names_of(icfg.get("family", "all")),
                                   labels, cs.edges_per_cell, alpha, method)
    else:
        tables = {f: wald_table(est, se, x_names, f, labels, cs.edges_per_cell, alpha, method)
                  for f in focus}
    for f in focus:
        tables[f].to_csv(out / f"cells_{f.replace(':', '_x_')}.csv", index=False)
    summ = summarize_tables(tables)
    summ.to_csv(out / "multiple_testing_summary.csv", index=False)
    print(f"\nSignificant cells (of {cs.C}), {method} at {alpha}, scope = {scope}:")
    print(summ.to_string(index=False))
    D.record_run(out, cfg, data)
    print(f"Results written to {out}/")
    return tables


if __name__ == "__main__":
    main()