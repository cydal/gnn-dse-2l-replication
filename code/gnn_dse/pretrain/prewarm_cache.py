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
import pickle
import sys
import time

print = functools.partial(print, flush=True)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pretrain_dataset import load_or_compute_graph_assets  # noqa: E402

_ENCODERS = None  # set once per worker process by _init_worker
_ENCODERS_PATH = None


def _init_worker():
    global _ENCODERS
    with open(_ENCODERS_PATH, "rb") as f:
        _ENCODERS = pickle.load(f)


def _warm_one(path):
    """Always delegates to load_or_compute_graph_assets, which does its own
    node_dim/edge_dim freshness check against _ENCODERS -- deliberately
    NOT short-circuiting on `os.path.exists(cache_path)` here, since that
    would skip the dimension check entirely and silently leave a stale
    cache (built under a different vocabulary) in place."""
    try:
        assets = load_or_compute_graph_assets(path, _ENCODERS)
        return "oversized" if assets.get("skip") else "ok"
    except Exception as e:
        return f"error: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus_dir", required=True)
    ap.add_argument("--manifest_name", default="manifest.txt")
    ap.add_argument(
        "--encoders_path", required=True,
        help="pickled GraphEncoders (e.g. from fit_pretrain_vocab.py) to feature-cache against.",
    )
    ap.add_argument("--workers", type=int, default=max(1, multiprocessing.cpu_count() - 1))
    args = ap.parse_args()

    global _ENCODERS_PATH
    _ENCODERS_PATH = args.encoders_path

    manifest_path = os.path.join(args.corpus_dir, args.manifest_name)
    with open(manifest_path) as f:
        names = [line.strip() for line in f if line.strip()]
    paths = [os.path.join(args.corpus_dir, n) for n in names]
    print(f"prewarming cache for {len(paths)} graphs with {args.workers} workers")

    t0 = time.time()
    counts = {"ok": 0, "oversized": 0, "error": 0}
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
