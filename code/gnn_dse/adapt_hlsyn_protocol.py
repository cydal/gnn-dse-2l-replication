"""GUIDANCE.md 2026-12-10: implement HLSyn baselines' own few-shot
adaptation protocol on top of our existing from-scratch baseline
checkpoint. No retraining of the base model -- only the per-kernel
mini-epoch fine-tuning this protocol itself calls for.

The actual protocol implementation now lives in eval_utils.py
(factored out 2026-12-11 so every Phase 1.5 input-representation
variant can reuse it without reimplementing it) -- see that module's
docstring and notes/STATUS.md 2026-12-05 for the full source-reading
writeup (read directly from repos/HLSyn/baselines/src/adapt.py/
config.py/train.py/test.py), including two corrections to GUIDANCE.md's
own summary of that source. This script is now just the CLI entry
point for running it against a single plain GNN_DSE_2L checkpoint.

Usage:
  python adapt_hlsyn_protocol.py --checkpoint ../../notes/best_model_regression_seed123.pt --split_seed 123
"""
import argparse
import functools
import json
import os
import sys

print = functools.partial(print, flush=True)

import torch

sys.path.insert(0, os.path.dirname(__file__))
from train import load_or_build_dataset, get_device
from model import GNN_DSE_2L
from dataset import REGRESSION_TARGETS
from eval_utils import run_adaptation_protocol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split_seed", type=int, default=123)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = get_device()
    encoders, graph_assets, splits = load_or_build_dataset("regression", args.split_seed)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model_state = ckpt.get("model_state", ckpt)
    print(f"loaded {args.checkpoint}")

    def model_factory():
        return GNN_DSE_2L(in_dim=encoders.node_dim, edge_dim=encoders.edge_dim, targets=REGRESSION_TARGETS).to(device)

    results = run_adaptation_protocol(model_factory, model_state, splits["ind_test"], device)

    print("\n" + "=" * 60)
    print(f"before_adaptation macro: {results['before_adaptation_macro']:.4f}")
    print(f"after_adaptation macro: {results['after_adaptation_macro']:.4f}")
    print("HLSyn paper Table 5 GNN-DSE-2L: zero-shot Ind 2.6587, Ind Adapt 1.6231 (compare after-adaptation to 1.6231)")

    out_path = args.out or (args.checkpoint + ".adapt_protocol.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
