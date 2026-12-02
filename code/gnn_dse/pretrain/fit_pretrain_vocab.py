"""Fit node/edge one-hot encoders on the pretraining corpus itself,
instead of reusing HLSyn's 82-category opcode vocabulary (see
notes/GUIDANCE.md, 2026-12-04: reusing HLSyn's vocab for featurizing the
much larger/more diverse pretraining corpus likely collapsed most of its
opcodes to "unknown" throughout pretraining, starving it of the
diversity the larger corpus was supposed to provide).

Reuses the already-cached parsed `networkx.DiGraph` from each graph's
`.featcache.pt` (written by pretrain_dataset.py/prewarm_cache.py) --
no need to re-parse the raw `.pb` protobuf, since the cache stores the
parsed graph itself (`payload["G"]`), independent of which encoders were
used to build the feature tensors from it.

Usage:
  python fit_pretrain_vocab.py --corpus_dir ../../../data/pretrain_corpus \
    --out ../../../data/pretrain_corpus/pretrain_vocab_encoders.pkl
"""
import argparse
import functools
import os
import pickle
import sys
import time

print = functools.partial(print, flush=True)

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from features import fit_encoders_from_graphs  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pretrain_dataset import CACHE_SUFFIX  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus_dir", required=True)
    ap.add_argument("--manifest_name", default="manifest.txt")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    manifest_path = os.path.join(args.corpus_dir, args.manifest_name)
    with open(manifest_path) as f:
        names = [line.strip() for line in f if line.strip()]

    t0 = time.time()
    graphs = []
    n_oversized, n_missing_cache = 0, 0
    for name in names:
        cache_path = os.path.join(args.corpus_dir, name + CACHE_SUFFIX)
        if not os.path.exists(cache_path):
            n_missing_cache += 1
            continue
        payload = torch.load(cache_path, weights_only=False)
        if payload.get("skip"):
            n_oversized += 1
            continue
        graphs.append(payload["G"])

    print(
        f"loaded {len(graphs)} usable graphs ({n_oversized} oversized-skipped, "
        f"{n_missing_cache} missing cache) in {time.time() - t0:.0f}s"
    )

    t0 = time.time()
    encoders = fit_encoders_from_graphs(graphs)
    print(f"fit encoders in {time.time() - t0:.0f}s")
    print(f"node_dim={encoders.node_dim} edge_dim={encoders.edge_dim}")
    print(f"ntype={len(encoders.ntype.categories_[0])} itype={len(encoders.itype.categories_[0])} "
          f"ftype={len(encoders.ftype.categories_[0])} btype={len(encoders.btype.categories_[0])}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(encoders, f)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
