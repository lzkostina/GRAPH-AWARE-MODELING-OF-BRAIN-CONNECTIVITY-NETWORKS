"""Shared data cache: read the raw waves once, reuse them in every experiment.

    python scripts/prepare_data.py config.yaml        # writes <cache>/ once

then, in scripts and notebooks,

    from graph_aware.data import load_cache
    D = load_cache("cache/")          # D.panel, D.cells, D.labels, D.Ybar, D.manifest

Cache layout (<cache>/):
  Y_edges.npy    (N_obs, E) float64, rows in Panel order. Opened memory-mapped,
                 so loading is instant; only the graph-aware fits read it.
  Ybar.npy       (N_obs, C) float64 cell means (equal weights). Everything that
                 works on cell means (LMM, change scores, permutations) uses
                 only this.
  panel.csv      one row per observation: subject_id, wave, the subject column,
                 every feature column (raw, not centered: centering is done by
                 the model code, and CV must re-center on training rows only),
                 plus age_between (person-mean age over the observations kept
                 after min_waves) and age_within (age - age_between).
  cells.npz      cell structure (system pairs, cell of each edge, ROI pairs) + labels.
  manifest.json  sizes, waves, settings hash, input fingerprints, file checksums.

Y_edges is float64 on purpose: the models cast Y to float64 internally, so a
float32 cache would cost a full float64 copy in memory at fit time and would
not reproduce the raw-path results exactly.

Every script records where its data came from (data_manifest.json and
config_used.yaml next to its results).
"""
import hashlib
import json
import os
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

from .cells import CellStructure, build_cells_from_gordon, cell_labels_from_gordon, edges_per_cell_from_ids
from .panel import Panel, stack_waves

CACHE_VERSION = 1
SPLIT_COLS = ("age_between", "age_within")
_FILES = ("Y_edges.npy", "Ybar.npy", "panel.csv", "cells.npz")


# ── config ───────────────────────────────────────────────────────────────

def read_config(config_path, require_inputs=True):
    """Load a YAML config and make relative paths relative to the config's
    folder. With require_inputs=True, all raw inputs must exist, unless a
    `cache:` is configured and already built (then the raw files are optional,
    e.g. on a cluster where only the cache was copied)."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise SystemExit(f"Config not found: {config_path.resolve()}")
    cfg = yaml.safe_load(open(config_path))
    return resolve_paths(cfg, config_path, require_inputs=require_inputs)


def resolve_paths(cfg, config_path, require_inputs=True):
    base = Path(config_path).resolve().parent

    def fix(p):
        p = Path(p).expanduser()
        return p if p.is_absolute() else base / p

    cfg["parcellation"] = fix(cfg["parcellation"])
    for w in cfg["waves"]:
        w["features"], w["connectomes"] = fix(w["features"]), fix(w["connectomes"])
    cfg["output_dir"] = fix(cfg.get("output_dir", "results"))
    if cfg.get("cache"):
        cfg["cache"] = fix(cfg["cache"])
    cfg["_config_path"] = str(Path(config_path).resolve())

    if require_inputs and not cache_exists(cfg.get("cache")):
        needed = [cfg["parcellation"]] + [w[k] for w in cfg["waves"] for k in ("features", "connectomes")]
        missing = [str(p) for p in needed if not Path(p).exists()]
        if missing:
            msg = "Input files not found:\n  " + "\n  ".join(missing)
            msg += f"\n(relative paths are read relative to the config folder: {base})"
            if "examples" in base.parts:
                msg += "\nFor the bundled example, regenerate the data with:\n  python examples/make_example_data.py"
            raise SystemExit(msg)
    return cfg


def data_settings(cfg) -> Dict:
    """The config entries that determine the cache contents. Paths enter only by
    file name, so the cache stays valid when data and cache move together
    (laptop -> cluster)."""
    return {
        "cache_version": CACHE_VERSION,
        "subject_col": cfg.get("subject_col", "Subject"),
        "network_col": cfg.get("network_col", "NetworkNumber"),
        "name_col": cfg.get("name_col", "Community"),
        "min_waves": int(cfg.get("min_waves", 2)),
        "time_invariant": list(cfg.get("time_invariant", []) or []),
        "parcellation": Path(cfg["parcellation"]).name,
        "waves": [{"name": w["name"], "features": Path(w["features"]).name,
                   "connectomes": Path(w["connectomes"]).name} for w in cfg["waves"]],
    }


def _hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def settings_hash(cfg) -> str:
    return _hash(data_settings(cfg))


def _file_sha(path, chunk=1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()[:16]


def input_fingerprints(cfg) -> Dict[str, Dict]:
    """CSV inputs by content hash (cheap); connectome .npy by size and shape
    (hashing several GB on every load would defeat the cache)."""
    out = {}
    for key, p in [("parcellation", cfg["parcellation"])] + \
                  [(f"{w['name']}/{k}", w[k]) for w in cfg["waves"] for k in ("features", "connectomes")]:
        p = Path(p)
        if not p.exists():
            out[key] = None
            continue
        if p.suffix == ".npy":
            arr = np.load(p, mmap_mode="r")
            out[key] = {"name": p.name, "size": p.stat().st_size, "shape": list(arr.shape),
                        "dtype": str(arr.dtype)}
        else:
            out[key] = {"name": p.name, "sha256": _file_sha(p)}
    return out


# ── age split ────────────────────────────────────────────────────────────

def age_split(panel: Panel, subject_col: str, age_col: str = "age"):
    """Person-mean age over the observations in the panel (i.e. after
    min_waves) and the deviation from it. Same computation as
    scripts/within_between.py has always used."""
    cov = panel.covariates
    pmean = cov.groupby(subject_col)[age_col].mean()
    between = cov[subject_col].map(pmean).to_numpy(dtype=np.float64)
    within = cov[age_col].to_numpy(dtype=np.float64) - between
    return between, within


def add_age_split(panel: Panel, subject_col: str, age_col: str = "age") -> Panel:
    """Add age_between / age_within to panel.covariates in place (no-op if present)."""
    if all(c in panel.covariates.columns for c in SPLIT_COLS):
        return panel
    clash = [c for c in SPLIT_COLS if c in panel.covariates.columns]
    if clash:
        raise ValueError(f"features already contain {clash}; rename them (reserved for the age split)")
    b, w = age_split(panel, subject_col, age_col)
    panel.covariates["age_between"] = b
    panel.covariates["age_within"] = w
    return panel


# ── dataset container ────────────────────────────────────────────────────

@dataclass
class Dataset:
    panel: Panel
    cells: CellStructure
    labels: List
    _Ybar: Optional[np.ndarray] = None
    manifest: Dict = field(default_factory=dict)
    path: Optional[Path] = None

    @property
    def Ybar(self) -> np.ndarray:
        """(N_obs, C) cell means; computed on first use when not cached."""
        if self._Ybar is None:
            self._Ybar = cell_means_chunked(self.panel.Y, self.cells.edges_per_cell, verbose=False)
        return self._Ybar

    def cell_averages(self, scheme="equal", n_folds=2, seed=0, verbose=True):
        """
        (N_obs, C) cell summaries for the cell-level LMM: "equal" = cell means
        (Ybar), "diag" / "block" = cross-fitted precision-weighted averages
        (graph_aware.weights). Weighted versions are computed once and saved
        in the cache folder (Ybar_<scheme>_k<folds>_s<seed>.npy + cell_weights
        CSV) when there is one, else kept in memory.
        """
        if scheme == "equal":
            return self.Ybar
        from .weights import crossfit_cell_averages
        key = f"Ybar_{scheme}_k{n_folds}_s{seed}"
        memo = self.__dict__.setdefault("_averages", {})
        if key in memo:
            return memo[key][0]
        fp = self.manifest.get("fingerprint")
        if self.path is not None:
            f, side = self.path / f"{key}.npy", self.path / f"{key}.json"
            if f.exists() and side.exists() and json.load(open(side)).get("fingerprint") == fp:
                Yb = np.load(f)
                info = pd.read_csv(self.path / f"{key}_cell_weights.csv")
                memo[key] = (Yb, info)
                if verbose:
                    print(f"Cell averages: {scheme} weights, cross-fitted ({n_folds} folds), from {f.name}")
                return Yb
        if verbose:
            print(f"Cell averages: computing {scheme} weights, cross-fitted over {n_folds} folds of children")
        Yb, info, _ = crossfit_cell_averages(self.panel.Y, self.panel.subject_id, self.cells.edges_per_cell,
                                             scheme=scheme, n_folds=n_folds, seed=seed, verbose=verbose)
        memo[key] = (Yb, info)
        if self.path is not None:
            np.save(self.path / f"{key}.npy", Yb)
            info.to_csv(self.path / f"{key}_cell_weights.csv", index=False)
            json.dump({"scheme": scheme, "n_folds": n_folds, "seed": seed, "fingerprint": fp},
                      open(self.path / f"{key}.json", "w"))
        return Yb

    def cell_average_info(self, scheme="equal", n_folds=2, seed=0):
        """Per-cell weight summary (lambda, effective number of edges, ...) after cell_averages()."""
        if scheme == "equal":
            return None
        return self.__dict__.get("_averages", {}).get(f"Ybar_{scheme}_k{n_folds}_s{seed}", (None, None))[1]

    @property
    def source(self) -> Dict:
        m = self.manifest
        return {"source": "cache" if self.path else "raw",
                "cache": str(self.path) if self.path else None,
                "fingerprint": m.get("fingerprint"),
                "settings_hash": m.get("settings_hash"),
                "created": m.get("created")}


def cell_means_chunked(Y, edges_per_cell, chunk=256, verbose=True):
    """Equal-weight cell means, rows processed in chunks so a memory-mapped Y
    is read once, sequentially. Row-wise identical to graph_aware.lmm.cell_means."""
    N = Y.shape[0]
    out = np.empty((N, len(edges_per_cell)), dtype=np.float64)
    t0 = time.time()
    for r0 in range(0, N, chunk):
        r1 = min(N, r0 + chunk)
        block = np.asarray(Y[r0:r1], dtype=np.float64)
        for c, e in enumerate(edges_per_cell):
            out[r0:r1, c] = block[:, e].mean(axis=1)
        if verbose and (r1 == N or (r0 // chunk) % 4 == 3):
            el = time.time() - t0
            print(f"  cell means: rows {r1}/{N}  elapsed {el:.0f}s, ETA {el / r1 * (N - r1):.0f}s")
    return out


def load_raw(cfg, verbose=True) -> Dataset:
    """Build the dataset from the raw waves (the pre-cache path)."""
    waves, names = [], []
    for w in cfg["waves"]:
        waves.append({"features": pd.read_csv(w["features"]),
                      "connectomes": np.load(w["connectomes"], mmap_mode="r")})
        names.append(w["name"])
    P = stack_waves(waves, subject_col=cfg.get("subject_col", "Subject"), wave_names=names,
                    min_waves=cfg.get("min_waves", 2), time_invariant=cfg.get("time_invariant", []),
                    verbose=verbose)
    cs, labels = _cells(cfg, P.Y.shape[1])
    return Dataset(P, cs, labels, manifest={"settings_hash": settings_hash(cfg)})


def _cells(cfg, E):
    regions = pd.read_csv(cfg["parcellation"], keep_default_na=False)  # Gordon "None" network must not become NaN
    ncol, mcol = cfg.get("network_col", "NetworkNumber"), cfg.get("name_col", "Community")
    cs = build_cells_from_gordon(regions, E, network_col=ncol)
    return cs, cell_labels_from_gordon(regions, cs, ncol, mcol)


def cell_average_settings(cfg) -> Dict:
    """`lmm: {cell_average: equal | diag | block, crossfit: {folds: 2, seed: 0}}`."""
    l = cfg.get("lmm", {}) or {}
    scheme = l.get("cell_average", "equal")
    cf = l.get("crossfit", {}) or {}
    return {"scheme": scheme, "n_folds": int(cf.get("folds", 2)), "seed": int(cf.get("seed", 0))}


def load_data(cfg, verbose=True) -> Dataset:
    """What every script calls: the cache if the config names one, else raw."""
    if cfg.get("cache"):
        if not cache_exists(cfg["cache"]):
            raise SystemExit(f"Cache {cfg['cache']} not built yet. Run:\n"
                             f"  python scripts/prepare_data.py {cfg.get('_config_path', 'config.yaml')}")
        return load_cache(cfg["cache"], cfg=cfg, verbose=verbose)
    if verbose:
        print("Data: reading raw waves (set `cache:` in the config to reuse a prepared cache)")
    return load_raw(cfg, verbose=verbose)


# ── write / read the cache ───────────────────────────────────────────────

def cache_exists(path) -> bool:
    return bool(path) and (Path(path) / "manifest.json").exists()


def _read_panel_csv(path, subject_col):
    return pd.read_csv(path, dtype={subject_col: str}, float_precision="round_trip")


def prepare_cache(cfg, cache_dir=None, overwrite=False, verbose=True) -> Dict:
    """Read the raw waves once and write the cache. Returns the manifest."""
    cache_dir = Path(cache_dir or cfg.get("cache") or "cache")
    if cache_exists(cache_dir) and not overwrite:
        raise FileExistsError(f"{cache_dir} exists; pass overwrite=True (--overwrite) to rebuild")
    t0 = time.time()
    tmp = cache_dir.with_name(cache_dir.name + f".tmp{os.getpid()}")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    subj = cfg.get("subject_col", "Subject")
    age_col = (cfg.get("model", {}) or {}).get("age_col", "age")

    try:
        # 1. stack the waves straight into a memory-mapped file
        waves, names = [], []
        for w in cfg["waves"]:
            waves.append({"features": pd.read_csv(w["features"]),
                          "connectomes": np.load(w["connectomes"], mmap_mode="r")})
            names.append(w["name"])
        if verbose:
            print(f"[1/4] stacking {len(waves)} waves into {cache_dir / 'Y_edges.npy'}")

        def alloc(shape, dtype):
            return np.lib.format.open_memmap(tmp / "Y_edges.npy", mode="w+", dtype=dtype, shape=shape)

        P = stack_waves(waves, subject_col=subj, wave_names=names,
                        min_waves=cfg.get("min_waves", 2), time_invariant=cfg.get("time_invariant", []),
                        verbose=verbose, alloc=alloc)
        P.Y.flush()
        cs, labels = _cells(cfg, P.Y.shape[1])
        if verbose:
            gb = P.Y.nbytes / 1e9
            print(f"      {P.N_obs} x {P.Y.shape[1]} float64 ({gb:.2f} GB), {cs.C} cells  "
                  f"[{time.time() - t0:.0f}s]")

        # 2. cell means
        if verbose:
            print("[2/4] cell means")
        Ybar = cell_means_chunked(P.Y, cs.edges_per_cell, verbose=verbose)
        np.save(tmp / "Ybar.npy", Ybar)

        # 3. panel table with the age split
        if verbose:
            print(f"[3/4] panel.csv (+ age split of '{age_col}')  [{time.time() - t0:.0f}s]")
        add_age_split(P, subj, age_col)
        tab = P.covariates.copy()
        tab.insert(0, "subject_id", P.subject_id)
        tab.to_csv(tmp / "panel.csv", index=False)
        back = _read_panel_csv(tmp / "panel.csv", subj).drop(columns="subject_id")
        try:  # the CSV must round-trip exactly, or results would drift from the raw path
            pd.testing.assert_frame_equal(back, P.covariates, check_dtype=False, check_exact=True)
        except AssertionError as e:
            raise RuntimeError(f"panel.csv does not round-trip exactly:\n{e}") from None

        # 4. cells + manifest
        if verbose:
            print(f"[4/4] cells.npz, manifest.json  [{time.time() - t0:.0f}s]")
        np.savez(tmp / "cells.npz", cells=cs.cells, cell_id_of_edge=cs.cell_id_of_edge,
                 tri_i=cs.tri_idx[0], tri_j=cs.tri_idx[1], roi_to_system=cs.roi_to_system,
                 labels=np.array(labels, dtype=str).reshape(-1, 2))
        checks = {f: _file_sha(tmp / f) for f in _FILES if f != "Y_edges.npy"}
        manifest = {
            "cache_version": CACHE_VERSION,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "config": cfg.get("_config_path"),
            "settings": data_settings(cfg),
            "settings_hash": settings_hash(cfg),
            "inputs": input_fingerprints(cfg),
            "N_subjects": int(P.N_subjects), "N_obs": int(P.N_obs),
            "E": int(P.Y.shape[1]), "C": int(cs.C),
            "wave_names": list(P.wave_names),
            "panel_report": P.report,
            "age_split": {"age_col": age_col, "columns": list(SPLIT_COLS)},
            "Y_edges": {"dtype": "float64", "shape": list(P.Y.shape)},
            "checksums": checks,
            "fingerprint": _hash(checks),
            "seconds": round(time.time() - t0, 1),
        }
        json.dump(manifest, open(tmp / "manifest.json", "w"), indent=2, default=int)
        del P
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise

    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    tmp.rename(cache_dir)
    if verbose:
        print(f"Cache written to {cache_dir}/ (fingerprint {manifest['fingerprint']}) "
              f"in {manifest['seconds']:.0f}s")
    return manifest


def load_cache(path, cfg=None, mmap=True, verbose=True) -> Dataset:
    """
    path : cache folder written by prepare_data.py.
    cfg  : optional resolved config. If given, the cache must have been built
           with the same data settings (waves, min_waves, time_invariant, ...),
           and raw inputs that are present must match their fingerprints.
    mmap : open Y_edges memory-mapped (default). False reads it into memory.
    """
    path = Path(path)
    if not cache_exists(path):
        raise FileNotFoundError(f"no cache at {path} (run scripts/prepare_data.py)")
    m = json.load(open(path / "manifest.json"))
    if m.get("cache_version") != CACHE_VERSION:
        raise RuntimeError(f"cache version {m.get('cache_version')} != {CACHE_VERSION}; rebuild it")
    if cfg is not None:
        h = settings_hash(cfg)
        if h != m["settings_hash"]:
            now, then = data_settings(cfg), m["settings"]
            diff = [k for k in now if now[k] != then.get(k)]
            raise RuntimeError(f"cache {path} was built with different data settings ({diff}). "
                               f"Rebuild: python scripts/prepare_data.py <config> --overwrite")
        stale = [k for k, v in input_fingerprints(cfg).items()
                 if v is not None and v != m["inputs"].get(k)]
        if stale:
            raise RuntimeError(f"raw inputs changed since the cache was built: {stale}. "
                               f"Rebuild with --overwrite")
    for f in _FILES:
        if not (path / f).exists():
            raise FileNotFoundError(f"cache incomplete: {path / f} missing")

    subj = m["settings"]["subject_col"]
    tab = _read_panel_csv(path / "panel.csv", subj)
    subject_id = tab.pop("subject_id").to_numpy(dtype=np.int64)
    subjects = np.sort(tab[subj].unique())
    if not np.array_equal(np.searchsorted(subjects, tab[subj].to_numpy()), subject_id):
        raise RuntimeError("panel.csv: subject_id does not match the subject column")
    Y = np.load(path / "Y_edges.npy", mmap_mode="r" if mmap else None)
    if list(Y.shape) != m["Y_edges"]["shape"] or Y.dtype != np.float64:
        raise RuntimeError(f"Y_edges.npy has shape {Y.shape} / {Y.dtype}, manifest says {m['Y_edges']}")
    P = Panel(Y, subject_id, tab["wave"].to_numpy(), tab, subjects, list(m["wave_names"]),
              dict(m["panel_report"]))

    z = np.load(path / "cells.npz")
    cid = z["cell_id_of_edge"]
    cs = CellStructure(z["cells"], cid, edges_per_cell_from_ids(cid, len(z["cells"])),
                       (z["tri_i"], z["tri_j"]), z["roi_to_system"])
    labels = [tuple(map(str, r)) for r in z["labels"]]
    Ybar = np.load(path / "Ybar.npy")
    if verbose:
        print(f"Data: cache {path} (fingerprint {m['fingerprint']}, built {m['created']}): "
              f"{m['N_subjects']} subjects, {m['N_obs']} observations, E={m['E']}, C={m['C']}")
    return Dataset(P, cs, labels, Ybar, m, path)


def record_run(out, cfg, data: Dataset):
    """Write config_used.yaml and data_manifest.json next to a script's results."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    yaml.safe_dump(json.loads(json.dumps(clean, default=str)), open(out / "config_used.yaml", "w"),
                   sort_keys=False)
    info = dict(data.manifest) if data.path else {"source": "raw", "settings_hash": settings_hash(cfg),
                                                  "settings": data_settings(cfg)}
    info["source"] = data.source
    json.dump(info, open(out / "data_manifest.json", "w"), indent=2, default=int)
