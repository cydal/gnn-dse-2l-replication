"""Convert HARP's pragma-containing design-point databases into HLSyn's
own design-JSON schema, and symlink the matching pragma-annotated gexf
graphs into one consolidated directory -- so the existing
features.py/graphs.py/dataset.py pipeline can be reused completely
unchanged for pretraining on this corpus (GUIDANCE.md 2026-12-05, item 2).

Confirmed before writing this: HARP's
`generated_graphs/{poly,machsuite}/processed/original/<kernel>_processed_result.gexf`
files are byte-structurally identical to HLSyn's own graphs (2mm: 354
nodes/566 edges, same pragma placeholder convention) -- this almost
certainly IS the same graph HLSyn's own dataset was built from. HARP's
`.db` files are double-pickled (outer dict of raw-pickle-bytes values;
each inner value unpickles to an `autodse.result.MerlinResult` with
`point`/`perf`/`res_util`/`valid` attributes -- exactly HLSyn's own JSON
field names). Verified safe to unpickle: the outer pickle has zero
GLOBAL opcodes (checked via pickletools before trusting it); the inner
one references only `autodse.result.MerlinResult` and stdlib
`builtins.getattr`, a real framework class already vendored in this repo
(`repos/HARP/src/autodse`), not arbitrary code.

**Critical, non-optional**: the 6 HLSyn official Ind-test kernels are
never read, converted, or symlinked here -- excluded at the kernel-list
stage, before any file is even opened, so there's no path by which they
could leak into the pretraining corpus in any form.

Usage:
  PYTHONPATH=<repo>/HARP/src python3 convert_harp_to_json.py \
    --harp_root <repo>/HARP/dse_database --db_version v18 \
    --out_designs_dir ../../../data/harp_designs \
    --out_graphs_dir ../../../data/harp_graphs
"""
import argparse
import functools
import os
import pickle
import sys

print = functools.partial(print, flush=True)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset import IND_TEST_KERNELS  # noqa: E402
from graphs import GRAPH_NAME_OVERRIDES  # noqa: E402

FAMILIES = ["poly", "machsuite"]


def find_db_files(harp_root, family, db_version, kernel):
    db_dir = os.path.join(harp_root, family, "databases", db_version)
    if not os.path.isdir(db_dir):
        return []
    prefix = kernel + "_result"
    return sorted(
        os.path.join(db_dir, f) for f in os.listdir(db_dir)
        if f.startswith(prefix) and f.endswith(".db")
    )


def load_kernel_points(db_paths, key_prefixes=None):
    """Returns {key_str: {"point":..., "perf":..., "res_util":..., "valid":...}}.
    `key_prefixes`, if given, must be the same length as db_paths -- prefixes
    each path's keys so merging multiple toolchain versions' point dicts
    (e.g. v20 + v21) for the same kernel can't collide on key string, even
    though the two versions sample largely-overlapping pragma configs."""
    merged = {}
    for i, path in enumerate(db_paths):
        key_prefix = key_prefixes[i] if key_prefixes else ""
        with open(path, "rb") as f:
            outer = pickle.load(f)
        skipped = 0
        for key, raw in outer.items():
            try:
                result = pickle.loads(raw)
            except Exception:
                skipped += 1
                continue
            if isinstance(result, dict):
                if "point" not in result:
                    skipped += 1
                    continue
                point = result.get("point")
                perf = result.get("perf", 0.0)
                res_util = dict(result.get("res_util", {}))
                valid = result.get("valid", False)
            elif hasattr(result, "point"):
                point = result.point
                perf = result.perf
                res_util = dict(result.res_util)
                valid = result.valid
            else:
                skipped += 1  # not a design-point result (e.g. stray metadata entry)
                continue
            key_str = key.decode("utf-8", "replace") if isinstance(key, bytes) else str(key)
            merged[key_prefix + key_str] = {"point": point, "perf": perf, "res_util": res_util, "valid": valid}
        if skipped:
            print(f"    ({skipped} non-result entries skipped in {os.path.basename(path)})")
    return merged


def discover_kernels(harp_root, db_versions):
    """Returns {kernel_name: family}, excluding HLSyn's Ind-test kernels entirely."""
    kernels = {}
    for family in FAMILIES:
        for db_version in db_versions:
            db_dir = os.path.join(harp_root, family, "databases", db_version)
            if not os.path.isdir(db_dir):
                continue
            for f in os.listdir(db_dir):
                if not f.endswith(".db"):
                    continue
                kernel = f.split("_result")[0]
                if kernel in IND_TEST_KERNELS:
                    continue  # never touch these, not even to list them
                kernels[kernel] = family
    return kernels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--harp_root", required=True)
    ap.add_argument(
        "--db_versions", default="v18",
        help="comma-separated list, e.g. 'v20,v21' -- merges multiple toolchain "
        "versions' design points per kernel (same underlying graph either way).",
    )
    ap.add_argument("--out_designs_dir", required=True)
    ap.add_argument("--out_graphs_dir", required=True)
    args = ap.parse_args()
    db_versions = args.db_versions.split(",")

    os.makedirs(args.out_designs_dir, exist_ok=True)
    os.makedirs(args.out_graphs_dir, exist_ok=True)

    kernels = discover_kernels(args.harp_root, db_versions)
    print(f"found {len(kernels)} non-Ind kernels in {db_versions}: {sorted(kernels)}")
    assert not (set(kernels) & set(IND_TEST_KERNELS)), "Ind-test kernel leaked into kernel list -- bug"

    n_converted, n_points_total = 0, 0
    for kernel, family in sorted(kernels.items()):
        db_paths, key_prefixes = [], []
        for db_version in db_versions:
            paths = find_db_files(args.harp_root, family, db_version, kernel)
            db_paths.extend(paths)
            key_prefixes.extend([f"{db_version}:"] * len(paths))
        if not db_paths:
            print(f"  skip {kernel}: no db files found")
            continue
        points = load_kernel_points(db_paths, key_prefixes=key_prefixes)

        gexf_stem = GRAPH_NAME_OVERRIDES.get(kernel, kernel)
        src_gexf = os.path.join(
            args.harp_root, "generated_graphs", family, "processed", "original",
            f"{gexf_stem}_processed_result.gexf",
        )
        if not os.path.exists(src_gexf):
            print(f"  skip {kernel}: no gexf at {src_gexf}")
            continue

        out_json = os.path.join(args.out_designs_dir, f"{kernel}.json")
        import json
        with open(out_json, "w") as f:
            json.dump(points, f)

        dst_gexf = os.path.join(args.out_graphs_dir, f"{gexf_stem}_processed_result.gexf")
        if os.path.lexists(dst_gexf):
            os.remove(dst_gexf)
        os.symlink(os.path.abspath(src_gexf), dst_gexf)

        n_converted += 1
        n_points_total += len(points)
        print(f"  {kernel} ({family}): {len(points)} design points")

    print(f"\nconverted {n_converted} kernels, {n_points_total} design points total")
    print(f"designs -> {args.out_designs_dir}")
    print(f"graphs  -> {args.out_graphs_dir}")


if __name__ == "__main__":
    main()
