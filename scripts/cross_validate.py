"""Out-of-sample validation for the graph-aware models, driven by the same
YAML config as fit_model.py plus a `cv:` block.

    python scripts/cross_validate.py config.yaml

Writes cv_summary.csv, cv_folds.csv and cv_cells.csv (no subject-level data).
"""
import argparse
import importlib.util
import json
from pathlib import Path

import pandas as pd
import yaml

import graph_aware as G
from graph_aware.cv import cross_validate

# reuse config handling from fit_model.py (same folder)
_spec = importlib.util.spec_from_file_location("fit_model", Path(__file__).with_name("fit_model.py"))
fm = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(fm)


def main(config_path=None):
    if config_path is None:
        ap = argparse.ArgumentParser()
        ap.add_argument("config", nargs="?", default="config.yaml")
        config_path = ap.parse_known_args()[0].config
    if not Path(config_path).exists():
        raise SystemExit(f"Config not found: {Path(config_path).resolve()}")
    print(f"Using config: {Path(config_path).resolve()}")
    cfg = fm.resolve_paths(yaml.safe_load(open(config_path)), config_path)
    ccfg = cfg.get("cv", {}) or {}
    out = Path(cfg["output_dir"]) / ccfg.get("subdir", "cv")
    out.mkdir(parents=True, exist_ok=True)

    waves, names = fm.load_waves(cfg)
    P = G.stack_waves(waves, subject_col=cfg.get("subject_col", "Subject"), wave_names=names,
                      min_waves=cfg.get("min_waves", 2),
                      time_invariant=cfg.get("time_invariant", []))
    regions = pd.read_csv(cfg["parcellation"], keep_default_na=False)
    ncol, mcol = cfg.get("network_col", "NetworkNumber"), cfg.get("name_col", "Community")
    cs = G.build_cells_from_gordon(regions, P.Y.shape[1], network_col=ncol)
    labels = G.cell_labels_from_gordon(regions, cs, ncol, mcol)

    mcfg = cfg.get("model", {})
    interactions = fm.parse_interactions(mcfg, mcfg.get("extra_covariates", []) or [])

    res = cross_validate(
        P, cs, mcfg, interaction_specs=interactions,
        models=ccfg.get("models", ["ols", "diag", "blockv"]),
        group_by=ccfg.get("group_by", "subject"),
        n_splits=ccfg.get("n_splits", 5),
        random_state=ccfg.get("random_state", 42),
        family_col=ccfg.get("family_col", "rel_family_id"),
        site_col=ccfg.get("site_col", "site_id_l"),
        ols_edge_intercepts=ccfg.get("ols_edge_intercepts", True),
    )

    cells = res["cells"]
    cells["system_a"] = [labels[c][0] for c in cells["cell"]]
    cells["system_b"] = [labels[c][1] for c in cells["cell"]]
    res["summary"].to_csv(out / "cv_summary.csv", index=False)
    res["folds"].to_csv(out / "cv_folds.csv", index=False)
    cells.to_csv(out / "cv_cells.csv", index=False)
    json.dump({"cv": ccfg, "panel": P.report, "interactions": interactions},
              open(out / "cv_settings.json", "w"), indent=2, default=str)
    print(f"Results written to {out}/")


if __name__ == "__main__":
    main()