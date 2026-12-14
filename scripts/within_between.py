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
the between part partly reflects attrition, not only age.

    python scripts/within_between.py config.yaml

Writes augmented feature files, the derived config and the usual fit_model.py
outputs to <output_dir>/within_between_<form>/.
"""
import argparse
import importlib.util
from pathlib import Path

import pandas as pd
import yaml

_here = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("fit_model", _here / "fit_model.py")
fm = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(fm)


def main(config_path=None):
    if config_path is None:
        ap = argparse.ArgumentParser()
        ap.add_argument("config", nargs="?", default="config.yaml")
        config_path = ap.parse_known_args()[0].config
    print(f"Using config: {Path(config_path).resolve()}")
    raw = yaml.safe_load(open(config_path))
    cfg = fm.resolve_paths(yaml.safe_load(open(config_path)), config_path)
    wcfg = raw.get("within_between", {}) or {}
    form = wcfg.get("form", "split")
    if form not in ("split", "mundlak"):
        raise ValueError("within_between.form must be 'split' or 'mundlak'")

    mcfg = dict(cfg.get("model", {}))
    age_col = mcfg.get("age_col", "age")
    subj = cfg.get("subject_col", "Subject")
    out = Path(cfg["output_dir"]) / f"within_between_{form}"
    (out / "features").mkdir(parents=True, exist_ok=True)

    # person-mean age over the observations that will enter the fit
    feats = [pd.read_csv(w["features"]) for w in cfg["waves"]]
    long = pd.concat([f[[subj, age_col]].assign(_w=t) for t, f in enumerate(feats)])
    long[subj] = long[subj].astype(str)
    n_w = long.groupby(subj)["_w"].nunique()
    keep = n_w.index[n_w >= cfg.get("min_waves", 2)]
    pmean = long[long[subj].isin(keep)].groupby(subj)[age_col].mean()

    new_waves = []
    for w, f in zip(cfg["waves"], feats):
        f = f.copy()
        m = f[subj].astype(str).map(pmean)
        f["age_between"] = m
        if form == "split":
            f["age_within"] = f[age_col] - m
        # subjects dropped by min_waves get NaN here; stack_waves drops them before fitting
        f = f.fillna({"age_between": 0.0, **({"age_within": 0.0} if form == "split" else {})})
        path = out / "features" / f"features_{w['name']}.csv"
        f.to_csv(path, index=False)
        new_waves.append({"name": w["name"], "features": str(path), "connectomes": str(w["connectomes"])})

    extra = list(mcfg.get("extra_covariates", []) or [])
    inter = fm.parse_interactions(mcfg, extra)
    if form == "split":
        mcfg["age_col"] = "age_within"
    mcfg["extra_covariates"] = extra + ["age_between"]
    if wcfg.get("interact_between", True):
        inter = inter + [("age_between", b if a == "age" else a) for a, b in inter if "age" in (a, b)]
    mcfg["interactions"] = [list(x) for x in inter]

    icfg = dict(cfg.get("inference", {}))
    focus = icfg.get("focus", ["age"])
    if focus != "all" and "age_between" not in focus:
        icfg["focus"] = list(focus) + ["age_between"]

    new = {k: v for k, v in raw.items() if k not in ("waves", "model", "inference", "output_dir")}
    new.update({"parcellation": str(cfg["parcellation"]), "waves": new_waves, "model": mcfg,
                "inference": icfg, "output_dir": str(out)})
    new.pop("within_between", None); new.pop("cv", None)
    if "lmm" in raw:
        new["lmm"] = raw["lmm"]
    new_cfg = out / "config_within_between.yaml"
    yaml.safe_dump(new, open(new_cfg, "w"), sort_keys=False)

    print(f"\nForm = {form}: 'age' = within-subject slope; 'age_between' = "
          + ("between-subject slope" if form == "split" else "between minus within (contextual effect)"))
    sd_b, sd_w = pmean.std(), (long[age_col] - long[subj].map(pmean)).std()
    print(f"SD of person-mean age = {sd_b:.2f}, SD of within-person deviation = {sd_w:.2f} "
          f"(units of '{age_col}')\n")
    fm.main(str(new_cfg))
    if wcfg.get("lmm", True):
        spec = importlib.util.spec_from_file_location("cell_average_lmm", _here / "cell_average_lmm.py")
        lm = importlib.util.module_from_spec(spec); spec.loader.exec_module(lm)
        print("\n--- cell-averaged LMM on the same split (use these for age_between) ---")
        lm.main(str(new_cfg))


if __name__ == "__main__":
    main()
