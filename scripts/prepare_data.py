"""Read the raw waves once and write the shared data cache.

    python scripts/prepare_data.py config.yaml              # writes <cache>/
    python scripts/prepare_data.py config.yaml --overwrite  # rebuild
    python scripts/prepare_data.py config.yaml --check      # is the cache current?

The cache folder is `cache:` in the config (default: cache/ next to the
config). After this, every script with the same config reads the cache instead
of the raw files; see graph_aware/data.py for the layout.

Disk: Y_edges.npy is N_obs x E x 8 bytes (2,409 subjects x 2 waves x 87,153
edges = 3.4 GB). Memory while building: about one wave of connectomes.
"""
import argparse
import sys
from pathlib import Path

from graph_aware import data as D


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", default="config.yaml")
    ap.add_argument("--overwrite", action="store_true", help="rebuild an existing cache")
    ap.add_argument("--check", action="store_true", help="only check that the cache matches the config")
    a = ap.parse_args(argv)

    cfg = D.read_config(a.config, require_inputs=not a.check)
    cfg.setdefault("cache", Path(a.config).resolve().parent / "cache")
    cache = Path(cfg["cache"])
    print(f"Using config: {Path(a.config).resolve()}\nCache: {cache}")

    if a.check or (D.cache_exists(cache) and not a.overwrite):
        if not D.cache_exists(cache):
            print("No cache yet.")
            return 1
        try:
            D.load_cache(cache, cfg=cfg)
        except RuntimeError as e:
            print(f"Cache is NOT current: {e}")
            return 1
        print("Cache is current." + ("" if a.check else " Use --overwrite to rebuild anyway."))
        return 0

    D.prepare_cache(cfg, cache, overwrite=a.overwrite)
    D.load_cache(cache, cfg=cfg)          # read it back once: shapes, ids, settings
    print("Add (or keep) this line in the config so the scripts use it:\n"
          f"  cache: {cache}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
