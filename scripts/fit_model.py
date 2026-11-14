"""Fit the graph-aware model on any number of waves, driven by a YAML config.

    python scripts/fit_model.py config.yaml

Writes only cell-level summaries (no subject-level data) to output_dir.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import graph_aware as G


def resolve_paths(cfg, config_path):
    """Make relative paths relative to the config file's folder (not the
    current directory), so the script works from anywhere. Then check that
    every input exists and list all missing ones at once."""
    base = Path(config_path).resolve().parent

    def fix(p):
        p = Path(p).expanduser()
        return p if p.is_absolute() else base / p

    cfg["parcellation"] = fix(cfg["parcellation"])
    for w in cfg["waves"]:
        w["features"], w["connectomes"] = fix(w["features"]), fix(w["connectomes"])
    cfg["output_dir"] = fix(cfg.get("output_dir", "results"))

    needed = [cfg["parcellation"]] + [w[k] for w in cfg["waves"] for k in ("features", "connectomes")]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        msg = "Input files not found:\n  " + "\n  ".join(missing)
        msg += f"\n(relative paths are read relative to the config folder: {base})"
        if "examples" in base.parts:
            msg += "\nFor the bundled example, regenerate the data with:\n  python examples/make_example_data.py"
        raise SystemExit(msg)
    return cfg


def load_waves(cfg):
    waves, names = [], []
    for w in cfg["waves"]:
        f = pd.read_csv(w["features"])
        Y = np.load(w["connectomes"], mmap_mode="r")
        waves.append({"features": f, "connectomes": Y})
        names.append(w["name"])
    return waves, names


def build_inputs(P, mcfg):
    age = P.centered(mcfg.get("age_col", "age"))
    extra_cols = mcfg.get("extra_covariates", []) or []
    extra = P.matrix(extra_cols) if extra_cols else None
    if extra is not None and mcfg.get("center_extra", True):
        extra = extra - extra.mean(axis=0)

    g_parts, g_names = [], []
    for col in mcfg.get("global_categorical", []) or []:
        M, nm = P.dummies(col)
        g_parts.append(M); g_names += nm
    num = mcfg.get("global_numeric", []) or []
    if num:
        g_parts.append(P.matrix(num)); g_names += list(num)
    Zg = np.column_stack(g_parts) if g_parts else None
    if Zg is not None:
        Zg = Zg - Zg.mean(axis=0)      # keeps the cell intercepts interpretable
    return age, extra, extra_cols, Zg, g_names


def parse_interactions(mcfg, extra_cols):
    """Accept [[a, b], ...] or ["a:b", ...]; terms must be 'age' or extra covariates."""
    allowed = ["age"] + list(extra_cols)
    specs = []
    for item in mcfg.get("interactions", []) or []:
        pair = item.split(":") if isinstance(item, str) else list(item)
        if len(pair) != 2:
            raise ValueError(f"interaction {item!r}: give exactly two terms")
        a, b = (str(x).strip() for x in pair)
        a = "age" if a == mcfg.get("age_col", "age") else a
        b = "age" if b == mcfg.get("age_col", "age") else b
        bad = [x for x in (a, b) if x not in allowed]
        if bad:
            raise ValueError(f"interaction {item!r}: {bad} not in age or extra_covariates "
                             f"(global covariates cannot enter interactions)")
        if a == b:
            raise ValueError(f"interaction {item!r}: use a squared column instead")
        if (a, b) in specs or (b, a) in specs:
            raise ValueError(f"interaction {item!r} listed twice")
        specs.append((a, b))
    return specs


def main(config_path=None):
    """Run from the shell (python scripts/fit_model.py [config.yaml]) or from
    Python/Jupyter (main("config.yaml")). Defaults to ./config.yaml."""
    if config_path is None:
        ap = argparse.ArgumentParser()
        ap.add_argument("config", nargs="?", default="config.yaml",
                        help="path to YAML config (default: ./config.yaml)")
        config_path = ap.parse_known_args()[0].config
    if not Path(config_path).exists():
        raise SystemExit(f"Config not found: {Path(config_path).resolve()}\n"
                         f"Copy config.example.yaml to config.yaml and edit the paths, "
                         f"or pass the path explicitly.")
    print(f"Using config: {Path(config_path).resolve()}")
    cfg = resolve_paths(yaml.safe_load(open(config_path)), config_path)
    out = cfg["output_dir"]; out.mkdir(parents=True, exist_ok=True)

    waves, names = load_waves(cfg)
    P = G.stack_waves(waves, subject_col=cfg.get("subject_col", "Subject"), wave_names=names,
                      min_waves=cfg.get("min_waves", 2),
                      time_invariant=cfg.get("time_invariant", []))

    regions = pd.read_csv(cfg["parcellation"], keep_default_na=False)  # Gordon "None" network must not become NaN
    ncol, mcol = cfg.get("network_col", "NetworkNumber"), cfg.get("name_col", "Community")
    cs = G.build_cells_from_gordon(regions, P.Y.shape[1], network_col=ncol)
    labels = G.cell_labels_from_gordon(regions, cs, ncol, mcol)

    mcfg = cfg.get("model", {})
    age, extra, extra_cols, Zg, g_names = build_inputs(P, mcfg)
    interactions = parse_interactions(mcfg, extra_cols)
    cls = {"blockv": G.GraphAwareBlockVEM, "diag": G.GraphAwareRandomInterceptEM}[mcfg.get("type", "blockv")]
    model = cls(Y=P.Y, age=age, subject_id=P.subject_id,
                cell_id_of_edge=cs.cell_id_of_edge, edges_per_cell=cs.edges_per_cell,
                extra_covariates=extra, covariate_names=extra_cols or None,
                global_covariates=Zg, global_covariate_names=g_names or None,
                interaction_specs=interactions,
                max_iter=mcfg.get("max_iter", 50), tol=float(mcfg.get("tol", 1e-6)))
    model.fit()

    icfg = cfg.get("inference", {})
    method, alpha = icfg.get("adjust_method", "BH"), icfg.get("alpha", 0.05)
    scope = icfg.get("adjust_scope", "per_covariate")
    if scope not in ("per_covariate", "global"):
        raise ValueError("inference.adjust_scope must be 'per_covariate' or 'global'")
    cell_covs = model.covariate_names_full[1:]          # everything except intercept

    def names(spec):
        if spec == "all":
            return list(cell_covs)
        lst = [":".join(f) if isinstance(f, (list, tuple)) else str(f) for f in spec]
        bad = [f for f in lst if f not in cell_covs]
        if bad:
            raise ValueError(f"unknown covariates {bad}; available: {cell_covs}")
        return lst

    focus_list = names(icfg.get("focus", ["age"]))
    family = names(icfg.get("family", "all")) if scope == "global" else []
    to_run = focus_list + [f for f in family if f not in focus_list]

    diags = {f: model.diagnostics(focus=f, cell_labels=labels, adjust_method=method, alpha=alpha)
             for f in to_run}

    p_glob = {}
    if scope == "global":
        p_glob = G.adjust_pvalues_pooled({f: diags[f]["focus_p_raw"] for f in family}, method=method)
        print(f"\nGlobal {method}: one correction over {len(family)} covariates x {cs.C} cells "
              f"= {len(family) * cs.C} tests")

    rows = []
    for f in to_run:
        d = diags[f]
        within_adj, within_sig = d["focus_p_adj"], d["focus_sig_adj"]
        table = {
            "cell": np.arange(cs.C),
            "system_a": [a for a, _ in labels], "system_b": [b for _, b in labels],
            "n_edges": d["n_edges"], "estimate": d["focus_alpha"], "se": d["focus_se"],
            "z": d["focus_z"], "p": d["focus_p_raw"],
        }
        if f in p_glob:
            glob_sig = p_glob[f] < alpha
            # p_adj / significant always follow adjust_scope; the other scheme is kept for comparison
            table.update(p_adj=p_glob[f], significant=glob_sig,
                         p_adj_within=within_adj, significant_within=within_sig)
        else:
            glob_sig = None
            table.update(p_adj=within_adj, significant=within_sig)
        if f in focus_list:
            pd.DataFrame(table).to_csv(out / f"cells_{f.replace(':', '_x_')}.csv", index=False)

        row = {"covariate": f, "in_global_family": f in p_glob,
               "sig_within": int(within_sig.sum())}
        if scope == "global":
            row.update(sig_global=int(glob_sig.sum()) if glob_sig is not None else None,
                       lost_global=int((within_sig & ~glob_sig).sum()) if glob_sig is not None else None,
                       gained_global=int((~within_sig & glob_sig).sum()) if glob_sig is not None else None)
        row["z_absmax"] = float(np.max(np.abs(d["focus_z"])))
        rows.append(row)

    mt = pd.DataFrame(rows)
    mt.to_csv(out / "multiple_testing_summary.csv", index=False)
    print(f"\nSignificant cells (of {cs.C}), {method} at {alpha}, scope = {scope}:")
    print(mt.to_string(index=False))

    summary = {"model": cls.__name__, "panel": P.report, "d": model.d,
               "covariates": model.covariate_names_full,
               "global_covariates": dict(zip(g_names, (model.gamma.tolist() if model.gamma is not None else []))),
               "log_likelihood": model.log_likelihood_history[-1][1],
               "n_iter": len(model.log_likelihood_history),
               "multiple_testing": {"method": method, "alpha": alpha, "scope": scope,
                                    "family": family or None}}
    json.dump(summary, open(out / "fit_summary.json", "w"), indent=2, default=int)
    print(f"Results written to {out}/")


if __name__ == "__main__":
    main()