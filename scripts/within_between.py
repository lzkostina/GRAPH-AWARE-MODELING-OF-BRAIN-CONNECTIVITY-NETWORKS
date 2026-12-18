"""Within/between decomposition of the age effect, refit with the graph-aware model.

Each subject's age is split into their person-mean age (between-subject) and
the deviation from it (within-subject, i.e. longitudinal change):

    age_nm = abar_m + (age_nm - abar_m)

Two parameterizations (`within_between.form` in the config):

  split    (default)  age -> age_within, plus age_between as an extra covariate.
           'age' in the output = WITHIN slope (longitudinal change);
           'age_between' = BETWEEN slope (cross-sectional difference).
  mundlak  keep age, add age_between. 'age' = WITHIN slope again, and
           'age_between' = between minus within (the contextual effect): its
           z tests per cell whether the two slopes differ.

Interactions listed with `age` use the within part (split) or total age
(mundlak). With `interact_between: true` (default) each age interaction is
repeated with age_between, so both parts have the same moderators.

Between / contextual z's from the graph-aware model are anticonservative
(person-mean age is constant within subject; see README, "Known issues").
With `within_between.lmm: true` (default) the cell-averaged LMM is also run on the derived
config, and its tables are the ones to use for age_between.

The person mean is taken over the observations that enter the fit (after
min_waves). Subjects who left the study early have younger person means, so
the between part partly reflects attrition, not only age. With a cache
(`cache:` in the config) the split is read from panel.csv; otherwise it is
computed the same way in memory.

    python scripts/within_between.py config.yaml

Writes the derived settings (config_within_between.yaml, a record of what was
fit) and the usual fit_model.py outputs to <output_dir>/within_between_<form>/.
The data are loaded once and shared by the graph-aware fit and the LMM.
"""
import argparse
import importlib.util
import json
from pathlib import Path

import yaml

from graph_aware import data as D

_here = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _here / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


fm = _load("fit_model")


def derive(cfg, form):
    """Model and inference settings for the split / mundlak refit (used by
    scripts/permutation_null.py too). Needs age_within / age_between in the panel."""
    wcfg = cfg.get("within_between", {}) or {}
    mcfg = dict(cfg.get("model", {}) or {})
    extra = list(mcfg.get("extra_covariates", []) or [])
    inter = fm.parse_interactions(mcfg, extra)
    if form == "split":
        mcfg["age_col"] = "age_within"
    mcfg["extra_covariates"] = extra + ["age_between"]
    if wcfg.get("interact_between", True):
        inter = inter + [("age_between", b if a == "age" else a) for a, b in inter if "age" in (a, b)]
    mcfg["interactions"] = [list(x) for x in inter]
    icfg = dict(cfg.get("inference", {}) or {})
    focus = icfg.get("focus", ["age"])
    if focus != "all" and "age_between" not in focus:
        icfg["focus"] = list(focus) + ["age_between"]
    return mcfg, icfg


def main(config_path=None):
    cfg = fm.load_config(config_path)
    return run(cfg, D.load_data(cfg))


def run(cfg, data):
    wcfg = cfg.get("within_between", {}) or {}
    form = wcfg.get("form", "split")
    if form not in ("split", "mundlak"):
        raise ValueError("within_between.form must be 'split' or 'mundlak'")

    age_col = (cfg.get("model", {}) or {}).get("age_col", "age")
    subj = cfg.get("subject_col", "Subject")
    out = Path(cfg["output_dir"]) / f"within_between_{form}"
    out.mkdir(parents=True, exist_ok=True)

    # person-mean age over the observations in the panel (after min_waves)
    P = data.panel
    cached_col = (data.manifest.get("age_split") or {}).get("age_col")
    if cached_col is not None and cached_col != age_col:      # cache split was for another column
        P.covariates = P.covariates.drop(columns=list(D.SPLIT_COLS))
    D.add_age_split(P, subj, age_col)

    mcfg, icfg = derive(cfg, form)

    new = {k: v for k, v in cfg.items() if k not in ("within_between", "cv")}
    new.update({"model": mcfg, "inference": icfg, "output_dir": out})
    record = {k: v for k, v in new.items() if not k.startswith("_")}
    yaml.safe_dump(json.loads(json.dumps(record, default=str)),
                   open(out / "config_within_between.yaml", "w"), sort_keys=False)

    print(f"\nForm = {form}: 'age' = within-subject slope; 'age_between' = "
          + ("between-subject slope" if form == "split" else "between minus within (contextual effect)"))
    cov = P.covariates
    sd_b = cov.groupby(subj)["age_between"].first().std()
    sd_w = cov["age_within"].std()
    print(f"SD of person-mean age = {sd_b:.2f}, SD of within-person deviation = {sd_w:.2f} "
          f"(units of '{age_col}')\n")
    fm.run(new, data)
    if wcfg.get("lmm", True):
        print("\n--- cell-averaged LMM on the same split (use these for age_between) ---")
        _load("cell_average_lmm").run(new, data)


if __name__ == "__main__":
    main()
