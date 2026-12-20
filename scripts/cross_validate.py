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

from graph_aware import data as D
from graph_aware.cv import cross_validate

# reuse config handling from fit_model.py (same folder)
_spec = importlib.util.spec_from_file_location("fit_model", Path(__file__).with_name("fit_model.py"))
fm = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(fm)


def main(config_path=None):
    cfg = fm.load_config(config_path)
    return run(cfg, D.load_data(cfg))


def run(cfg, data):
    ccfg = cfg.get("cv", {}) or {}
    out = Path(cfg["output_dir"]) / ccfg.get("subdir", "cv")
    out.mkdir(parents=True, exist_ok=True)
    P, cs, labels = data.panel, data.cells, data.labels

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
    json.dump({"cv": ccfg, "panel": P.report, "interactions": interactions, "data": data.source},
              open(out / "cv_settings.json", "w"), indent=2, default=str)
    D.record_run(out, cfg, data)
    print(f"Results written to {out}/")
    return res


if __name__ == "__main__":
    main()