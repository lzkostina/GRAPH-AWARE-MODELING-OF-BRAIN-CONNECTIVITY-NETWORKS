"""Compare two result folders across every covariate both have tables for.

    python scripts/compare_runs.py results/full/cell_average_lmm results/full/cell_average_lmm_block \\
           --names lmm block

Each folder holds cells_<covariate>.csv tables (fit_model.py writes them to
output_dir, cell_average_lmm.py to output_dir/cell_average_lmm[_<scheme>]).
Run the fits with `inference: {focus: all}` to get a table for every covariate.

Per covariate: significant cells in A and in B, in both, only in A, only in
B, Jaccard overlap, sign agreement among cells significant in both,
correlation of z, and the median ratio |z_B| / |z_A|. Then SE_B / SE_A by cell
size, pooled over covariates (a growing gap with cell size is the signature
of an overfitted covariance). Uses the per-covariate `significant` column;
--global uses `significant_global` where both tables have it.

Writes <A>/compare_<nameA>_vs_<nameB>.csv (or --out).
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

SIZE_BINS = [0, 100, 300, 700, 1300, np.inf]
SIZE_LABELS = ["<=100", "101-300", "301-700", "701-1300", ">1300"]


def tables(folder):
    out = {}
    for f in sorted(Path(folder).glob("cells_*.csv")):
        out[re.sub(r"^cells_", "", f.stem)] = pd.read_csv(f)
    return out


def compare(A, B, sig_col="significant"):
    rows, se_rows = [], []
    for cov in sorted(set(A) & set(B)):
        a, b = A[cov].sort_values("cell"), B[cov].sort_values("cell")
        if len(a) != len(b) or not np.array_equal(a["cell"].to_numpy(), b["cell"].to_numpy()):
            raise ValueError(f"{cov}: the two tables have different cells")
        col = sig_col if (sig_col in a and sig_col in b) else "significant"
        sa, sb = a[col].to_numpy(bool), b[col].to_numpy(bool)
        za, zb = a["z"].to_numpy(float), b["z"].to_numpy(float)
        both = sa & sb
        ok = np.isfinite(za) & np.isfinite(zb)
        rows.append({
            "covariate": cov, "sig_A": int(sa.sum()), "sig_B": int(sb.sum()), "both": int(both.sum()),
            "only_A": int((sa & ~sb).sum()), "only_B": int((sb & ~sa).sum()),
            "jaccard": both.sum() / max((sa | sb).sum(), 1),
            "sign_agree_both": float(np.mean(np.sign(za[both]) == np.sign(zb[both]))) if both.any() else np.nan,
            "corr_z": float(np.corrcoef(za[ok], zb[ok])[0, 1]) if ok.sum() > 2 else np.nan,
            "median_abs_z_ratio_B_over_A": float(np.median(np.abs(zb[ok]) / np.maximum(np.abs(za[ok]), 1e-12))),
        })
        if "se" in a and "se" in b and "n_edges" in a:
            se_rows.append(pd.DataFrame({"covariate": cov, "n_edges": a["n_edges"].to_numpy(),
                                         "se_ratio": b["se"].to_numpy() / a["se"].to_numpy()}))
    res = pd.DataFrame(rows)
    by_size = None
    if se_rows:
        s = pd.concat(se_rows)
        s["size"] = pd.cut(s["n_edges"], SIZE_BINS, labels=SIZE_LABELS)
        by_size = s.groupby("size", observed=True).agg(cells=("n_edges", "size"),
                                                       median_se_ratio_B_over_A=("se_ratio", "median"))
    return res, by_size


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("A"); ap.add_argument("B")
    ap.add_argument("--names", nargs=2, default=["A", "B"])
    ap.add_argument("--global", dest="glob", action="store_true", help="use significant_global")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    TA, TB = tables(a.A), tables(a.B)
    if not set(TA) & set(TB):
        raise SystemExit(f"no common cells_*.csv tables in {a.A} and {a.B}")
    res, by_size = compare(TA, TB, "significant_global" if a.glob else "significant")
    nA, nB = a.names
    shown = res.rename(columns=lambda c: c.replace("_A", f"_{nA}").replace("_B", f"_{nB}")
                       .replace("B_over_A", f"{nB}_over_{nA}"))
    print(f"\n{nA} = {a.A}\n{nB} = {a.B}\n")
    print(shown.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    if by_size is not None:
        print(f"\nSE {nB} / SE {nA} by cell size (median over covariates and cells):")
        print(by_size.to_string(float_format=lambda x: f"{x:.2f}"))
    only = sorted(set(TA) ^ set(TB))
    if only:
        print(f"\nTables in only one folder (not compared): {only}")
    out = Path(a.out) if a.out else Path(a.A) / f"compare_{nA}_vs_{nB}.csv"
    shown.to_csv(out, index=False)
    print(f"\nWritten to {out}")
    return res


if __name__ == "__main__":
    main()
