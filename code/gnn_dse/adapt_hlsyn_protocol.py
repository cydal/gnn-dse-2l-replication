"""GUIDANCE.md 2026-12-10: implement HLSyn baselines' own few-shot
adaptation protocol (read directly from repos/HLSyn/baselines/src/
adapt.py, config.py, train.py, test.py -- see notes/STATUS.md 2026-12-05
for the full source-reading writeup, including two corrections to
GUIDANCE.md's own summary) on top of our existing from-scratch baseline
checkpoint. No retraining of the base model -- only the per-kernel
mini-epoch fine-tuning this protocol itself calls for.

Per kernel (6 Ind kernels, already zero training signal in our main
split): shuffle(seed=123), split 30/70 -- the 30% chunk is the final
holdout actually evaluated on, the 70% chunk is the pool adaptation
points are drawn from (confirmed from source; GUIDANCE.md's summary had
this backwards). For repeat in 0..4: sample 20 points from the 70% pool
with an independently-seeded RNG (seed=repeat, not literally replicating
HLSyn's same-seed-plus-in-place-mutation trick -- equivalent in intent,
documented deviation), fine-tune a fresh copy of the checkpoint's full
model (AdamW lr=1e-4 weight_decay=0.01, no scheduler, matching the
source and GUIDANCE.md's exemption for this step) for 10 mini-epochs
over just those 20 points, evaluate on the 30% holdout. "before"
RMSE is the un-adapted checkpoint evaluated once per kernel on the same
holdout. RMSE = sum of 5 per-target RMSEs (matches our own
evaluate_regression's "ALL" and the source's 'tot/avg' row). Final
numbers: macro average (mean across kernels for before; mean across all
kernel*repeat for after) -- matches the source's own aggregation
(_avg_plusminus_std_for_li over the flattened list), not pooled.

Usage:
  python adapt_hlsyn_protocol.py --checkpoint ../../notes/best_model_regression_seed123.pt --split_seed 123
"""
import argparse
import copy
import functools
import json
import math
import os
import random
import sys

print = functools.partial(print, flush=True)

import torch
import torch.nn.functional as F
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from train import load_or_build_dataset, get_device
from model import GNN_DSE_2L
from dataset import REGRESSION_TARGETS, IND_TEST_KERNELS

TEST_HOLDOUT_RATIO = 0.3
ADAPTATION_NUM_DP = 20
NUM_MINI_EPOCHS = 10
REPEAT_TIMES = 5
LR = 1e-4
WEIGHT_DECAY = 0.01


@torch.no_grad()
def eval_rmse(model, dataset_subset, device):
    model.eval()
    loader = DataLoader(dataset_subset, batch_size=64, shuffle=False)
    sums = {t: 0.0 for t in REGRESSION_TARGETS}
    n = 0
    for batch in loader:
        batch = batch.to(device)
        out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        bsz = batch.y.size(0)
        n += bsz
        for i, t in enumerate(REGRESSION_TARGETS):
            sums[t] += F.mse_loss(out[t].float(), batch.y[:, i], reduction="sum").item()
    rmse_per_target = {t: math.sqrt(sums[t] / n) for t in REGRESSION_TARGETS}
    return sum(rmse_per_target.values()), rmse_per_target


def fine_tune(model_state, in_dim, edge_dim, dataset_subset, device):
    model = GNN_DSE_2L(in_dim=in_dim, edge_dim=edge_dim, targets=REGRESSION_TARGETS).to(device)
    model.load_state_dict(copy.deepcopy(model_state))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loader = DataLoader(dataset_subset, batch_size=len(dataset_subset), shuffle=True)
    model.train()
    for epoch in range(NUM_MINI_EPOCHS):
        for batch in loader:
            batch = batch.to(device)
            opt.zero_grad()
            out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            loss = sum(F.mse_loss(out[t], batch.y[:, i]) for i, t in enumerate(REGRESSION_TARGETS))
            loss.backward()
            opt.step()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split_seed", type=int, default=123)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = get_device()
    encoders, graph_assets, splits = load_or_build_dataset("regression", args.split_seed)
    model = GNN_DSE_2L(in_dim=encoders.node_dim, edge_dim=encoders.edge_dim, targets=REGRESSION_TARGETS).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model_state = ckpt.get("model_state", ckpt)
    model.load_state_dict(model_state)
    print(f"loaded {args.checkpoint}")

    ind_dataset = splits["ind_test"]
    by_kernel = {}
    for i, rec in enumerate(ind_dataset.records):
        by_kernel.setdefault(rec.kernel, []).append(i)

    results = {"before_adaptation": {}, "after_adaptation": {}}
    for kernel in sorted(IND_TEST_KERNELS):
        idxs = by_kernel.get(kernel, [])
        rng = random.Random(123)
        idxs_shuffled = idxs[:]
        rng.shuffle(idxs_shuffled)
        r1 = int(len(idxs_shuffled) * TEST_HOLDOUT_RATIO)
        holdout_idxs = idxs_shuffled[:r1]
        pool_idxs = idxs_shuffled[r1:]
        print(f"\n{kernel}: n={len(idxs)} holdout={len(holdout_idxs)} pool={len(pool_idxs)}")
        assert len(pool_idxs) >= ADAPTATION_NUM_DP, f"{kernel}: pool too small ({len(pool_idxs)} < {ADAPTATION_NUM_DP})"

        holdout_subset = Subset(ind_dataset, holdout_idxs)
        before_all, before_per_target = eval_rmse(model, holdout_subset, device)
        results["before_adaptation"][kernel] = before_all
        print(f"  before_adaptation: ALL={before_all:.4f}")

        after_vals = []
        for repeat in range(REPEAT_TIMES):
            rep_rng = random.Random(repeat)
            adapt_idxs = rep_rng.sample(pool_idxs, ADAPTATION_NUM_DP)
            adapt_subset = Subset(ind_dataset, adapt_idxs)
            adapted_model = fine_tune(model_state, encoders.node_dim, encoders.edge_dim, adapt_subset, device)
            after_all, _ = eval_rmse(adapted_model, holdout_subset, device)
            after_vals.append(after_all)
            print(f"  repeat {repeat}: after_adaptation ALL={after_all:.4f}")
        results["after_adaptation"][kernel] = after_vals

    print("\n" + "=" * 60)
    before_vals = list(results["before_adaptation"].values())
    before_macro = sum(before_vals) / len(before_vals)
    print(f"before_adaptation macro (mean of {len(before_vals)} per-kernel RMSEs): {before_macro:.4f}")

    all_after = [v for vals in results["after_adaptation"].values() for v in vals]
    after_macro = sum(all_after) / len(all_after)
    print(f"after_adaptation macro (mean of {len(all_after)} kernel*repeat RMSEs): {after_macro:.4f}")
    print(f"paper's reported after-adaptation number: 2.659")

    results["before_adaptation_macro"] = before_macro
    results["after_adaptation_macro"] = after_macro

    out_path = args.out or (args.checkpoint + ".adapt_protocol.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
