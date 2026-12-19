"""Within-cell heterogeneity of the age effect (graph_aware.heterogeneity).

    python scripts/cell_heterogeneity.py config.yaml            # settings below
    python scripts/cell_heterogeneity.py config.yaml --B 5      # quick test / timing

Per cell, from edge-level age slopes (change scores, or within-child OLS when
visits differ): a test of the mean slope (= the change-score referee on the
cell mean), a test of spread (do the cell's edges change differently with
age?), and their combination (`any`: does anything in the cell change with
age?), with permutation nulls from the same scheme as permutation_null.py.

Design as permutation_null.py / cell_average_lmm.py: age, extra covariates and
interactions (rebuilt from the permuted age); columns that do not vary within
child (site, sex, ...) difference out. Children are shuffled within
`permutation.within` (default site_id_l).

Config (all optional; B, seed and within fall back to `permutation:`):

    heterogeneity:
      B: 500            # permutations (the spread null per cell is fitted from them)
      seed: 0
      chunk_edges: 4000 # edges held in memory at a time (whole cells)
      subdir: cell_heterogeneity

Writes to <output_dir>/<subdir>/:
  cells.csv     per cell: n_edges, mean_slope, z_mean, p_mean, spread_obs,
                spread_null_mean, p_spread (scaled chi-square fitted to the
                permutation null), p_spread_perm (empirical), p_any (Cauchy
                combination of p_mean and p_spread), tau (SD of the true edge
                slopes in the cell, slope units), tau_over_mean, share_same_sign
                (normal approximation: share of edges whose true slope has the
                sign of the cell mean), sig_mean / sig_spread / sig_any (BH or
                inference.adjust_method at inference.alpha over the cells)
  edges.csv.gz  per edge: cell, slope, z (observed data)
  perm_stats.npz  slope, mean (z), spread for every permutation (row 0 = observed)
  summary.csv   counts, overlap, null rejection rates (leave-one-out over the
                permutations; should be about alpha)
"""
import argparse
import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd

from graph_aware import data as D
from graph_aware import heterogeneity as H
from graph_aware.cv import fold_inputs

_here = Path(__file__).resolve().parent
def _load(name):
    spec = importlib.util.spec_from_file_location(name, _here / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


fm = _load("fit_model")
pn = _load("permutation_null")


def main(argv=None, config_path=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default="config.yaml")
    ap.add_argument("--B", type=int)
    ap.add_argument("--chunk-edges", type=int)
    a = ap.parse_args(argv if argv is not None else ([config_path] if config_path else None))
    cfg = fm.load_config(a.config)
    return run(cfg, D.load_data(cfg), a)


def run(cfg, data, args=None):
    pcfg = dict(cfg.get("permutation", {}) or {})
    hcfg = dict(cfg.get("heterogeneity", {}) or {})
    B = int(getattr(args, "B", None) or hcfg.get("B", pcfg.get("B", 500)))
    seed = int(hcfg.get("seed", pcfg.get("seed", 0)))
    chunk = int(getattr(args, "chunk_edges", None) or hcfg.get("chunk_edges", 4000))
    icfg = cfg.get("inference", {}) or {}
    adj, alpha = icfg.get("adjust_method", "BH"), float(icfg.get("alpha", 0.05))
    out = Path(cfg["output_dir"]) / hcfg.get("subdir", "cell_heterogeneity")
    out.mkdir(parents=True, exist_ok=True)
    D.record_run(out, cfg, data)

    P, cs, labels = data.panel, data.cells, data.labels
    mcfg = cfg.get("model", {}) or {}
    inter = fm.parse_interactions(mcfg, mcfg.get("extra_covariates", []) or [])
    inp = fold_inputs(P, mcfg, np.ones(P.N_obs, bool))
    within = pcfg.get("within", "site_id_l" if "site_id_l" in P.covariates else None)
    strata = pn._strata(P, within)
    print(f"Within-cell heterogeneity of the age effect: {cs.C} cells, {cs.E} edges, B={B}, "
          f"children shuffled within {within or 'the whole sample'}, {adj} at {alpha}", flush=True)

    t0 = time.time()
    st, edges = H.permutation_stats(P.Y, inp["age"], inp["extra"], inp["extra_cols"], inter,
                                    P.subject_id, P.wave, cs.edges_per_cell, B=B, seed=seed,
                                    strata=strata, chunk_edges=chunk)
    cell, summ = H.summarize(st, adj, alpha)
    summ = {"B": B, "seconds": round(time.time() - t0), **summ}

    sizes = np.array([len(e) for e in cs.edges_per_cell])
    pd.DataFrame({"cell": np.arange(cs.C), "system_a": [x for x, _ in labels],
                  "system_b": [y for _, y in labels], "n_edges": sizes, **cell}).to_csv(
        out / "cells.csv", index=False)
    pd.DataFrame({"edge": np.arange(cs.E), "cell": cs.cell_id_of_edge, **edges}).to_csv(
        out / "edges.csv.gz", index=False)
    np.savez_compressed(out / "perm_stats.npz", **{k: v for k, v in st.items() if k != "kind"})
    pd.DataFrame([summ]).to_csv(out / "summary.csv", index=False)

    print(f"\nage, {adj} at {alpha} over {cs.C} cells ({summ['kind']} slopes, {B} permutations):")
    print(f"  mean   {summ['sig_mean']:3d} cells   (cell-average slope; null rejection {summ['null_reject_mean']:.3f})")
    print(f"  spread {summ['sig_spread']:3d} cells   (edges change differently; null rejection {summ['null_reject_spread']:.3f})")
    print(f"  any    {summ['sig_any']:3d} cells   (mean or spread; null rejection {summ['null_reject_any']:.3f})"
          f" -> {summ['any_not_mean']} not found by the mean, {summ['mean_not_any']} found only by the mean")
    print(f"  in cells with a significant mean: median tau / |mean slope| "
          f"{summ['median_tau_over_mean_sig_mean']:.2f}, median share of edges with the mean's sign "
          f"{summ['median_share_same_sign_sig_mean']:.2f}")
    print(f"Results written to {out}/")
    return summ


if __name__ == "__main__":
    main()
