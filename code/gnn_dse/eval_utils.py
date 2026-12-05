"""Shared evaluation utilities for Phase 1.5 (GUIDANCE.md 2026-12-11):
the HLSyn few-shot adaptation protocol (originally adapt_hlsyn_protocol.py,
2026-12-10), factored out so every input-representation variant reports
Trans RMSE + after-adaptation Ind RMSE the same way, without
reimplementing it per variant. See notes/STATUS.md 2026-12-05 for the
full source-reading writeup this implementation is based on (read
directly from repos/HLSyn/baselines/src/adapt.py/config.py/train.py/
test.py), including two corrections to GUIDANCE.md's own summary of
that source.

`model_factory` (a zero-arg callable returning a fresh, already-
`.to(device)`'d model instance with the right architecture for whatever
input representation is being tested) decouples this from GNN_DSE_2L's
exact constructor signature -- different variants (embedding tables,
structural features, ...) need different `in_dim`/model classes, so the
model-building decision belongs to the caller, not this module.

`forward_fn`/`make_loader` (GUIDANCE.md 2026-12-12): further decouples
this from PyG's `Data`/`Batch`-specific `model(x, edge_index, edge_attr,
batch)` call signature and `torch_geometric.loader.DataLoader`, so a
genuinely different architecture (e.g. a text-based CodeT5 model, no
graph at all -- see codet5_baseline.py) can reuse the exact same
adaptation-protocol loop. Defaults match every existing (graph-based)
caller's prior behavior exactly, so none of them needed to change.
"""
import copy
import functools
import math
import random

print = functools.partial(print, flush=True)

import torch
import torch.nn.functional as F
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader as PyGDataLoader

from dataset import REGRESSION_TARGETS, IND_TEST_KERNELS

TEST_HOLDOUT_RATIO = 0.3
ADAPTATION_NUM_DP = 20
NUM_MINI_EPOCHS = 10
REPEAT_TIMES = 5
ADAPT_LR = 1e-4
ADAPT_WEIGHT_DECAY = 0.01


def default_make_loader(dataset_subset, batch_size, shuffle):
    return PyGDataLoader(dataset_subset, batch_size=batch_size, shuffle=shuffle)


def default_forward_fn(model, batch, device):
    """Returns (out_dict, y) where out_dict maps target name -> (bsz,)
    prediction tensor and y is the (bsz, n_targets) ground truth."""
    batch = batch.to(device)
    out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
    return out, batch.y


@torch.no_grad()
def eval_rmse(model, dataset_subset, device, batch_size=64, make_loader=default_make_loader, forward_fn=default_forward_fn):
    model.eval()
    loader = make_loader(dataset_subset, batch_size, False)
    sums = {t: 0.0 for t in REGRESSION_TARGETS}
    n = 0
    for batch in loader:
        out, y = forward_fn(model, batch, device)
        bsz = y.size(0)
        n += bsz
        for i, t in enumerate(REGRESSION_TARGETS):
            sums[t] += F.mse_loss(out[t].float(), y[:, i], reduction="sum").item()
    rmse_per_target = {t: math.sqrt(sums[t] / n) for t in REGRESSION_TARGETS}
    return sum(rmse_per_target.values()), rmse_per_target


def fine_tune(
    model_factory, model_state, dataset_subset, device, lr=ADAPT_LR, weight_decay=ADAPT_WEIGHT_DECAY,
    num_mini_epochs=NUM_MINI_EPOCHS, make_loader=default_make_loader, forward_fn=default_forward_fn,
):
    model = model_factory()
    model.load_state_dict(copy.deepcopy(model_state))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loader = make_loader(dataset_subset, len(dataset_subset), True)
    model.train()
    for epoch in range(num_mini_epochs):
        for batch in loader:
            opt.zero_grad()
            out, y = forward_fn(model, batch, device)
            loss = sum(F.mse_loss(out[t], y[:, i]) for i, t in enumerate(REGRESSION_TARGETS))
            loss.backward()
            opt.step()
    return model


def run_adaptation_protocol(
    model_factory, model_state, ind_dataset, device, verbose=True,
    make_loader=default_make_loader, forward_fn=default_forward_fn,
    lr=ADAPT_LR, weight_decay=ADAPT_WEIGHT_DECAY, num_mini_epochs=NUM_MINI_EPOCHS,
):
    """Returns a results dict: {before_adaptation: {kernel: rmse}, after_adaptation:
    {kernel: [rmse x REPEAT_TIMES]}, before_adaptation_macro, after_adaptation_macro}."""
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
        if verbose:
            print(f"\n{kernel}: n={len(idxs)} holdout={len(holdout_idxs)} pool={len(pool_idxs)}")
        assert len(pool_idxs) >= ADAPTATION_NUM_DP, f"{kernel}: pool too small ({len(pool_idxs)} < {ADAPTATION_NUM_DP})"

        holdout_subset = Subset(ind_dataset, holdout_idxs)
        model = model_factory()
        model.load_state_dict(model_state)
        before_all, _ = eval_rmse(model, holdout_subset, device, make_loader=make_loader, forward_fn=forward_fn)
        results["before_adaptation"][kernel] = before_all
        if verbose:
            print(f"  before_adaptation: ALL={before_all:.4f}")

        after_vals = []
        for repeat in range(REPEAT_TIMES):
            rep_rng = random.Random(repeat)
            adapt_idxs = rep_rng.sample(pool_idxs, ADAPTATION_NUM_DP)
            adapt_subset = Subset(ind_dataset, adapt_idxs)
            adapted_model = fine_tune(
                model_factory, model_state, adapt_subset, device,
                lr=lr, weight_decay=weight_decay, num_mini_epochs=num_mini_epochs,
                make_loader=make_loader, forward_fn=forward_fn,
            )
            after_all, _ = eval_rmse(adapted_model, holdout_subset, device, make_loader=make_loader, forward_fn=forward_fn)
            after_vals.append(after_all)
            if verbose:
                print(f"  repeat {repeat}: after_adaptation ALL={after_all:.4f}")
        results["after_adaptation"][kernel] = after_vals

    before_vals = list(results["before_adaptation"].values())
    results["before_adaptation_macro"] = sum(before_vals) / len(before_vals)
    all_after = [v for vals in results["after_adaptation"].values() for v in vals]
    results["after_adaptation_macro"] = sum(all_after) / len(all_after)
    return results
