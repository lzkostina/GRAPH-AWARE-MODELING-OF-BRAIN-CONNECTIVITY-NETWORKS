"""Permutation null for the age effect (graph_aware.permutation).

    python scripts/permutation_null.py config.yaml               # settings from `permutation:`
    python scripts/permutation_null.py config.yaml --B 3         # quick test
    python scripts/permutation_null.py config.yaml --fresh       # discard saved permutations

Same design as cell_average_lmm.py / fit_model.py (model: block): age, extra
covariates, interactions (rebuilt from the permuted age) and site. Only age is
permuted; see graph_aware/permutation.py for the scheme.

Config block (all optional):

    permutation:
      B: 200                 # permutations (row 0 of every output = observed data)
      seed: 0
      methods: [lmm, change] # cell-mean LMM and the model-free referee
      within: site_id_l      # shuffle children only within this (time-invariant) column; null = all
      n_jobs: -1             # parallel permutations for the fast methods (-1 = all cores)
      mode: age              # age | between
    (lmm.cell_average: equal | diag | block chooses the cell summary for the
    fast methods; weighted versions go to permutation_null[_between]_<scheme>/)
      graph_aware_B: 0       # > 0: also fit the graph-aware model (model.type, model.random_effects) on
                             #   permutations 0..graph_aware_B, one at a time (slow, ~full memory)

With `mode: between` the age split is used instead (split form, as in
within_between.py: age_within + age_between, age interactions repeated with
age_between): person-mean ages are shuffled between children with the same
number of visits in the same site, deviations kept, and `age_between` is
tested. That is the null "no between-child age effect"; it is not a null for
the Mundlak contextual effect. Only lmm (and graph_aware) apply. Output goes
to permutation_null_between/.

Significance per permutation = cells of the tested term significant after
inference.adjust_method over the 120 cells at inference.alpha (per-covariate
scope, whatever inference.adjust_scope says).

Writes to <output_dir>/permutation_null/:
  perm_z.csv          perm, method, cell, z (appended after every permutation;
                      a rerun resumes where it stopped)
  perm_counts.csv     significant cells and max|z| per permutation and method
  perm_summary.csv    per method: observed count, null mean / max, P(any
                      significant), 95% max|z| threshold, family-wise count,
                      per-test rejection rate at alpha (unadjusted; should be
                      alpha under the null) and its SD across permutations
  perm_cells_<m>.csv  per cell: observed z, permutation p, max-T adjusted p
"""
import argparse
import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd

from graph_aware import data as D
from graph_aware import permutation as PM
from graph_aware.cv import fold_inputs

_here = Path(__file__).resolve().parent
def _load(name):
    spec = importlib.util.spec_from_file_location(name, _here / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


fm = _load("fit_model")
wb = _load("within_between")

FAST = ("lmm", "change")


def _fmt(s):
    s = float(s)
    return f"{s:.0f}s" if s < 60 else (f"{int(s // 60)}m{int(s % 60):02d}s" if s < 3600
                                       else f"{int(s // 3600)}h{int(s % 3600 // 60):02d}m")


def _strata(P, col):
    if not col:
        return None
    if col not in P.covariates.columns:
        raise KeyError(f"permutation.within: column '{col}' not found")
    per = pd.DataFrame({"s": P.subject_id, "g": P.covariates[col].astype(str).to_numpy()})
    if (per.groupby("s")["g"].nunique() > 1).any():
        raise ValueError(f"permutation.within: '{col}' varies within child; list it under time_invariant")
    return per.groupby("s")["g"].first().reindex(np.arange(P.N_subjects)).to_numpy()


def _load_done(path, C=None):
    """Saved z's; with C, only (perm, method) pairs that have all C cells (an
    interrupted write is redone)."""
    if not path.exists():
        return pd.DataFrame(columns=["perm", "method", "cell", "z"])
    z = pd.read_csv(path).drop_duplicates(["perm", "method", "cell"], keep="last")
    if C is not None:
        n = z.groupby(["perm", "method"])["cell"].transform("size")
        z = z[n == C]
    return z


def _append(path, b, method, z):
    pd.DataFrame({"perm": b, "method": method, "cell": np.arange(len(z)), "z": z}).to_csv(
        path, mode="a", header=not path.exists(), index=False)


def main(argv=None, config_path=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default="config.yaml")
    ap.add_argument("--B", type=int)
    ap.add_argument("--n-jobs", type=int)
    ap.add_argument("--methods", nargs="+")
    ap.add_argument("--graph-aware-B", type=int)
    ap.add_argument("--fresh", action="store_true", help="discard saved permutations")
    a = ap.parse_args(argv if argv is not None else ([config_path] if config_path else None))
    cfg = fm.load_config(a.config)
    return run(cfg, D.load_data(cfg), a)


def run(cfg, data, args=None):
    pcfg = dict(cfg.get("permutation", {}) or {})
    for k, v in {"B": getattr(args, "B", None), "n_jobs": getattr(args, "n_jobs", None),
                 "methods": getattr(args, "methods", None),
                 "graph_aware_B": getattr(args, "graph_aware_B", None)}.items():
        if v is not None:
            pcfg[k] = v
    B, seed = int(pcfg.get("B", 200)), int(pcfg.get("seed", 0))
    methods = [m for m in pcfg.get("methods", list(FAST)) if m in FAST]
    bad = [m for m in pcfg.get("methods", []) if m not in FAST]
    if bad:
        raise ValueError(f"permutation.methods: unknown {bad}; use {list(FAST)} (+ graph_aware_B)")
    n_jobs, ga_B = int(pcfg.get("n_jobs", -1)), int(pcfg.get("graph_aware_B", 0))
    icfg = cfg.get("inference", {}) or {}
    adj, alpha = icfg.get("adjust_method", "BH"), float(icfg.get("alpha", 0.05))
    strict = bool((cfg.get("lmm", {}) or {}).get("strict", False))

    mode = pcfg.get("mode", "age")
    if mode not in ("age", "between"):
        raise ValueError("permutation.mode must be 'age' or 'between'")
    if mode == "between" and "change" in methods:
        methods = [m for m in methods if m != "change"]
        print("  mode between: the change-score referee does not apply (between effects difference out)")
    ca = D.cell_average_settings(cfg)
    default_sub = "permutation_null" if mode == "age" else "permutation_null_between"
    if ca["scheme"] != "equal":
        default_sub += f"_{ca['scheme']}"
    out = Path(cfg["output_dir"]) / pcfg.get("subdir", default_sub)
    out.mkdir(parents=True, exist_ok=True)
    zfile = out / "perm_z.csv"
    if getattr(args, "fresh", False) and zfile.exists():
        zfile.unlink()
    D.record_run(out, cfg, data)

    P, cs, labels = data.panel, data.cells, data.labels
    mcfg = cfg.get("model", {}) or {}
    focus = "age"
    if mode == "between":
        subj, age_col = cfg.get("subject_col", "Subject"), mcfg.get("age_col", "age")
        cached = (data.manifest.get("age_split") or {}).get("age_col")
        if cached is not None and cached != age_col:
            P.covariates = P.covariates.drop(columns=list(D.SPLIT_COLS))
        D.add_age_split(P, subj, age_col)
        mcfg = wb.derive(cfg, "split")[0]
        focus = "age_between"
    inter = fm.parse_interactions(mcfg, mcfg.get("extra_covariates", []) or [])
    inp = fold_inputs(P, mcfg, np.ones(P.N_obs, bool))          # same design as cell_average_lmm.py
    strata = _strata(P, pcfg.get("within", "site_id_l" if "site_id_l" in P.covariates else None))
    n_strata = 1 if strata is None else len(np.unique(strata))
    print(f"Permutation null for {focus}: B={B}, methods={methods}"
          + (f" + graph_aware (B={ga_B})" if ga_B else "")
          + f", shuffling children within {pcfg.get('within', 'site_id_l') if strata is not None else 'the whole sample'}"
          f" ({n_strata} groups), {adj} at {alpha}")

    done = _load_done(zfile, cs.C)
    have = {m: set(done.loc[done["method"] == m, "perm"]) for m in methods + ["graph_aware"]}
    todo = [b for b in range(B + 1) if any(b not in have[m] for m in methods)]
    if len(todo) < B + 1:
        print(f"  resuming: {B + 1 - len(todo)} of {B + 1} permutations already in {zfile.name}")

    # ── fast methods, permutations in parallel ──
    if todo and methods:
        from joblib import Parallel, delayed
        Ybar = data.cell_averages(**ca)
        jobs = (delayed(PM.one_permutation)(b, seed, inp["age"], inp["extra"], inp["extra_cols"], inter,
                                            inp["Zg"], Ybar, P.subject_id, P.wave, strata,
                                            [m for m in methods if b not in have[m]], strict, mode)
                for b in todo)
        t0, n = time.time(), 0
        for b, zs in Parallel(n_jobs=n_jobs, return_as="generator_unordered")(jobs):
            for m, z in zs.items():
                _append(zfile, b, m, z)
            n += 1
            el = time.time() - t0
            tag = "observed" if b == 0 else f"perm {b}"
            counts = "  ".join(f"{m}={PM.sig_count(z, adj, alpha)}" for m, z in zs.items())
            print(f"  [{n}/{len(todo)}] {tag:>9s}: {counts}  | elapsed {_fmt(el)}, "
                  f"ETA {_fmt(el / n * (len(todo) - n))}", flush=True)

    # ── graph-aware, one fit at a time ──
    if ga_B:
        ga_todo = [b for b in range(min(ga_B, B) + 1) if b not in have["graph_aware"]]
        if ga_todo:
            age, extra, extra_cols, Zg, g_names = fm.build_inputs(P, mcfg)
            cls = fm.G.model_class(mcfg)
            t0 = time.time()
            for i, b in enumerate(ga_todo, 1):
                ab, exb = age, extra
                if b and mode == "age":
                    ab = PM.permute_age(age, P.subject_id, P.wave, PM.perm_rng(seed, b), strata)
                elif b:
                    k = extra_cols.index("age_between")
                    exb = np.array(extra, copy=True)
                    col = PM.permute_between(exb[:, k], P.subject_id, P.wave, PM.perm_rng(seed, b), strata)
                    exb[:, k] = col - col.mean()
                print(f"\n  graph_aware ({cls.__name__}) {'observed' if b == 0 else f'perm {b}'} "
                      f"[{i}/{len(ga_todo)}]")
                model = cls(Y=P.Y, age=ab, subject_id=P.subject_id,
                            cell_id_of_edge=cs.cell_id_of_edge, edges_per_cell=cs.edges_per_cell,
                            extra_covariates=exb, covariate_names=extra_cols or None,
                            global_covariates=Zg, global_covariate_names=g_names or None,
                            interaction_specs=inter, max_iter=mcfg.get("max_iter", 50),
                            tol=float(mcfg.get("tol", 1e-6)))
                model.fit()
                se_kw = {"se_type": icfg["se_type"]} if icfg.get("se_type") else {}
                z = model.diagnostics(focus=focus, adjust_method=adj, alpha=alpha, **se_kw)["focus_z"]
                _append(zfile, b, "graph_aware", np.asarray(z, float))
                el = time.time() - t0
                print(f"  graph_aware {'observed' if b == 0 else f'perm {b}'}: "
                      f"{PM.sig_count(z, adj, alpha)} cells | elapsed {_fmt(el)}, "
                      f"ETA {_fmt(el / i * (len(ga_todo) - i))}", flush=True)
                del model

    # ── summaries (from everything saved so far) ──
    allz = _load_done(zfile, cs.C)
    rows, count_rows = [], []
    for m in [x for x in ["lmm", "change", "graph_aware"] if x in set(allz["method"])]:
        Z = allz[allz["method"] == m].pivot(index="perm", columns="cell", values="z").sort_index()
        if 0 not in Z.index:
            continue
        Z = Z.loc[[0] + [b for b in Z.index if 0 < b <= B]]
        summ, cells = PM.summarize(Z.to_numpy(), adj, alpha)
        rows.append({"method": m, **summ})
        for b, z in zip(Z.index, Z.to_numpy()):
            count_rows.append({"perm": b, "method": m, "sig": PM.sig_count(z, adj, alpha),
                               "max_abs_z": float(np.nanmax(np.abs(z)))})
        pd.DataFrame({"cell": np.arange(cs.C), "system_a": [x for x, _ in labels],
                      "system_b": [y for _, y in labels], **cells,
                      "significant_perm": cells["p_perm"] < alpha,
                      "significant_maxT": cells["p_maxT"] < alpha}).to_csv(
            out / f"perm_cells_{m}.csv", index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "perm_summary.csv", index=False)
    pd.DataFrame(count_rows).to_csv(out / "perm_counts.csv", index=False)
    print(f"\n{focus}, {adj} at {alpha} over {cs.C} cells:")
    for r in rows:
        print(f"  {r['method']:>11s}: observed {r['observed_sig']:3d} cells | null mean "
              f"{r['null_mean_sig']:.2f}, max {r['null_max_sig']}, P(any) {r['p_any_sig']:.2f} "
              f"over {r['n_perm']} perms | 95% null max|z| {r['maxz_threshold']:.2f} -> "
              f"{r['fwer_sig']} cells family-wise | per-test rejection at {alpha}: "
              f"null {r['null_reject_rate']:.3f} (SD {r['null_reject_rate_sd']:.3f}), "
              f"observed {r['observed_reject_rate']:.3f}")
    print(f"Results written to {out}/")
    return summary


if __name__ == "__main__":
    main()
