"""Precompute pretrain_dataset.py's on-disk feature cache for every graph
in the sampled corpus, in parallel across all CPU cores, before training
starts -- so epoch 1 is already GPU-bound instead of paying the full
protobuf-parse + featurize + loop/alias-detection cost serially inside the
training loop's DataLoader workers.

Usage:
  python prewarm_cache.py --corpus_dir ../../../data/pretrain_corpus
"""
import argparse
import functools
import multiprocessing
import os
import sys
import time

print = functools.partial(print, flush=True)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from features import fit_encoders  # noqa: E402
from graphs import kernel_names  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pretrain_dataset import load_or_compute_graph_assets, CACHE_SUFFIX  # noqa: E402

DATA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data", "data")
DESIGNS_DIR = os.path.join(DATA_ROOT, "designs", "v18")
GRAPHS_DIR = os.path.join(DATA_ROOT, "graphs")

_ENCODERS = None  # set once per worker process by _init_worker


def _init_worker():
    global _ENCODERS
    hlsyn_kernels = kernel_names(DESIGNS_DIR)
    _ENCODERS, _ = fit_encoders(GRAPHS_DIR, hlsyn_kernels)


def _warm_one(path):
    if os.path.exists(path + CACHE_SUFFIX):
        return "already_cached"
    try:
        assets = load_or_compute_graph_assets(path, _ENCODERS)
        return "oversized" if assets.get("skip") else "ok"
    except Exception as e:
        return f"error: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus_dir", required=True)
    ap.add_argument("--manifest_name", default="manifest.txt")
    ap.add_argument("--workers", type=int, default=max(1, multiprocessing.cpu_count() - 1))
    args = ap.parse_args()

    manifest_path = os.path.join(args.corpus_dir, args.manifest_name)
    with open(manifest_path) as f:
        names = [line.strip() for line in f if line.strip()]
    paths = [os.path.join(args.corpus_dir, n) for n in names]
    print(f"prewarming cache for {len(paths)} graphs with {args.workers} workers")

    t0 = time.time()
    counts = {"ok": 0, "already_cached": 0, "oversized": 0, "error": 0}
    with multiprocessing.Pool(args.workers, initializer=_init_worker) as pool:
        for i, result in enumerate(pool.imap_unordered(_warm_one, paths, chunksize=16)):
            key = "error" if result.startswith("error") else result
            counts[key] += 1
            if key == "error":
                print(f"  {result}")
            if (i + 1) % 1000 == 0:
                print(f"  {i + 1}/{len(paths)} done ({time.time() - t0:.0f}s) -- {counts}")

    print(f"done in {time.time() - t0:.0f}s -- {counts}")


if __name__ == "__main__":
    main()
