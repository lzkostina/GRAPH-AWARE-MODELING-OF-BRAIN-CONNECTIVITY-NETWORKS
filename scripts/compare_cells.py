"""Compare two cell tables (cells_*.csv from fit_model.py or the analyses/ scripts).

    python scripts/compare_cells.py A.csv B.csv [--names graph_aware lmm]

Reports the overlap of significant cells, sign agreement and correlations of
estimates and z, and lists the cells significant in only one table.
"""
import argparse

import numpy as np
import pandas as pd


def compare(a_path, b_path, names=("A", "B")):
    A, B = pd.read_csv(a_path), pd.read_csv(b_path)
    m = A.merge(B, on="cell", suffixes=("_a", "_b"))
    sa, sb = m["significant_a"].astype(bool), m["significant_b"].astype(bool)
    both, union = (sa & sb).sum(), (sa | sb).sum()
    same_sign = (np.sign(m["estimate_a"]) == np.sign(m["estimate_b"]))
    na, nb = names
    print(f"cells: {len(m)}   significant: {na} {sa.sum()}, {nb} {sb.sum()}, both {both}, "
          f"Jaccard {both / union if union else float('nan'):.2f}")
    print(f"sign agreement: all cells {same_sign.mean():.2f}, cells significant in both "
          f"{same_sign[sa & sb].mean() if both else float('nan'):.2f}")
    print(f"corr(estimate) {np.corrcoef(m['estimate_a'], m['estimate_b'])[0, 1]:.3f}   "
          f"corr(z) {np.corrcoef(m['z_a'], m['z_b'])[0, 1]:.3f}   "
          f"median |z_{nb}| / |z_{na}| {np.median(np.abs(m['z_b']) / np.abs(m['z_a'])):.2f}")
    cols = ["cell", "system_a_a", "system_b_a", "estimate_a", "z_a", "estimate_b", "z_b"]
    for lab, mask in [(f"only {na}", sa & ~sb), (f"only {nb}", sb & ~sa)]:
        if mask.any():
            print(f"\n{lab} ({mask.sum()}):")
            print(m.loc[mask, cols].rename(columns={"system_a_a": "sys_a", "system_b_a": "sys_b",
                                                    "estimate_a": f"est_{na}", "z_a": f"z_{na}",
                                                    "estimate_b": f"est_{nb}", "z_b": f"z_{nb}"})
                  .to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--names", nargs=2, default=["A", "B"])
    a = ap.parse_args()
    compare(a.a, a.b, a.names)
