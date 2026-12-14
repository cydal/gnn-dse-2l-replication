"""Phase 2: delta-accuracy evaluation for HARP / HARP+block-MoE / HARP+
II-estimate checkpoints -- the HARP-architecture counterpart to
eval_delta_accuracy.py (which only handles the plain GNN_DSE_2L family).

Design choice, different from eval_delta_accuracy.py's first version:
rather than hand-rolling feature construction and cross-checking it
against the trusted pipeline (--validate mode), this script reuses
harp_dataset.py's LazyHarpDataset directly for every single prediction.
That removes the hand-rolled-construction bug class by construction --
there is only one code path, and it's the same one harp_train.py itself
uses -- instead of needing a second implementation to go wrong and a
validation step to catch it. (eval_delta_accuracy.py's existing
--validate mode and hand-rolled path are left as-is; not worth
re-churning already-tested code for this.)

Same metric definitions, same reporting split (Trans vs Ind, per-kernel)
as eval_delta_accuracy.py -- see that file's docstring for the full
rationale.
"""
import argparse
import json
import math
import os
import random
import sys

import torch
from torch.utils.data import Subset
from torch_geometric.data import Batch

PHASE2_DIR = os.path.dirname(os.path.abspath(__file__))
GNN_DSE_DIR = os.path.dirname(PHASE2_DIR)
sys.path.insert(0, GNN_DSE_DIR)
sys.path.insert(0, os.path.join(GNN_DSE_DIR, "harp"))

from dataset import IND_TEST_KERNELS, build_records_for_kernel  # noqa: E402
from eval_utils import (  # noqa: E402
    fine_tune, TEST_HOLDOUT_RATIO, ADAPTATION_NUM_DP, NUM_MINI_EPOCHS, REPEAT_TIMES, ADAPT_LR, ADAPT_WEIGHT_DECAY,
)
from harp.harp_dataset import (  # noqa: E402
    HLSYN_DESIGNS_DIR, load_harp_graph, build_harp_graph_assets, build_harp_dataset, LazyHarpDataset,
)
from harp.harp_model import HARPNet  # noqa: E402
from features import fit_encoders_from_graphs  # noqa: E402
from graphs import kernel_names  # noqa: E402

DEFAULT_PAIRS_PATH = os.path.join(GNN_DSE_DIR, "..", "..", "notes", "pragma_pairs_v18.json")
PERF_LOG2_NORMALIZER = 1e7


def point_key(point):
    return json.dumps(point, sort_keys=True)


def load_harp_model_and_assets(checkpoint_path, device, hidden=None, block_moe=None, block_moe_num_experts=None, ii_estimate=None):
    """Loads a HARP checkpoint and builds a matching model.

    2026-12-13 correction, important: harp_train.py's periodic checkpoint
    never actually saved "args" at all (unlike train.py/codet5_baseline.py,
    which both do -- a real gap, fixed going forward, but every checkpoint
    trained before that fix has no stored config to self-detect from).
    Loading one of those without passing the real config explicitly
    silently defaulted to wrong values (hidden=64 instead of the real
    256, block_moe=False even when actually True) and crashed with a
    tensor-size mismatch. The 4 keyword args above are the explicit
    override path for exactly that situation -- pass them for any
    checkpoint trained before the harp_train.py fix. If a future
    checkpoint DOES have stored args (because it was trained after the
    fix) and no override is passed for a given value, that stored value
    is used instead of a blind default."""
    ckpt = torch.load(checkpoint_path, map_location=device)
    ckpt_args = ckpt.get("args", {})

    if not ckpt_args and hidden is None and block_moe is None and ii_estimate is None:
        raise ValueError(
            f"checkpoint at {checkpoint_path} has no stored 'args' (trained before the harp_train.py fix) "
            "and no explicit --hidden/--block_moe/--ii_estimate overrides were given. Refusing to guess -- "
            "pass the real config explicitly for this checkpoint."
        )

    hidden = hidden if hidden is not None else (ckpt_args.get("hidden") or 64)
    separate_T = not ckpt_args.get("no_separate_T")
    gae_T = separate_T and not ckpt_args.get("no_gae_T")
    block_moe = block_moe if block_moe is not None else bool(ckpt_args.get("block_moe"))
    block_moe_num_experts = block_moe_num_experts if block_moe_num_experts is not None else (ckpt_args.get("block_moe_num_experts") or 4)
    ii_estimate = ii_estimate if ii_estimate is not None else bool(ckpt_args.get("ii_estimate"))

    kernels = kernel_names(HLSYN_DESIGNS_DIR)
    graphs = [load_harp_graph(k) for k in kernels]
    encoders = fit_encoders_from_graphs(graphs)
    graph_assets = build_harp_graph_assets(kernels, encoders, ii_estimate=ii_estimate)
    in_dim = next(iter(graph_assets.values())).x.shape[1]

    model = HARPNet(
        in_dim=in_dim, edge_dim=encoders.edge_dim, targets=["perf", "util-LUT", "util-FF", "util-DSP", "util-BRAM"],
        hidden=hidden, separate_T=separate_T, gae_T=gae_T, block_moe=block_moe,
        block_moe_num_experts=block_moe_num_experts, ii_estimate=ii_estimate,
    ).to(device)

    state_dict = ckpt.get("best_state") or ckpt.get("model_state")
    if state_dict is None:
        raise ValueError(f"checkpoint at {checkpoint_path} has neither 'best_state' nor 'model_state' key")
    model.load_state_dict(state_dict)
    model.eval()
    print(
        f"loaded HARP checkpoint config: hidden={hidden} separate_T={separate_T} gae_T={gae_T} "
        f"block_moe={block_moe} block_moe_num_experts={block_moe_num_experts} ii_estimate={ii_estimate} "
        f"-> in_dim={in_dim} edge_dim={encoders.edge_dim}"
    )
    resolved_config = {
        "hidden": hidden, "separate_T": separate_T, "gae_T": gae_T, "block_moe": block_moe,
        "block_moe_num_experts": block_moe_num_experts, "ii_estimate": ii_estimate,
        "split_seed": ckpt_args.get("split_seed", 123),
    }
    return model, graph_assets, encoders, resolved_config


@torch.no_grad()
def predict_perf_log2(model, data, device):
    batch = Batch.from_data_list([data]).to(device)
    out = model(
        batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.context_mask, batch.scope_mask,
        batch.pragma_vec, pragma_mask=batch.pragma_mask, pragmas=batch.pragmas, block_mask=batch.block_mask,
        x_struct=getattr(batch, "x_struct", None),
    )
    return out["perf"].item()


def evaluate_kernel(kernel, pairs, model, assets, device, is_ind):
    records = build_records_for_kernel(HLSYN_DESIGNS_DIR, kernel, task="regression")
    by_key = {point_key(r.point): r for r in records}

    results = []
    for pair in pairs:
        from_rec = by_key.get(point_key(pair["from_point"]))
        to_rec = by_key.get(point_key(pair["to_point"]))
        if from_rec is None or to_rec is None:
            continue
        # LazyHarpDataset is the trusted pipeline itself -- reused directly, not reimplemented.
        ds = LazyHarpDataset([from_rec, to_rec], {kernel: assets})
        from_data, to_data = ds[0], ds[1]
        pred_from = predict_perf_log2(model, from_data, device)
        pred_to = predict_perf_log2(model, to_data, device)
        pred_delta = pred_to - pred_from
        true_delta = pair["delta_perf_log2"]
        if true_delta is None:
            continue
        results.append({
            "kernel": kernel,
            "pragma_dim": pair["pragma_dim"],
            "pred_delta": pred_delta,
            "true_delta": true_delta,
            "sign_match": (pred_delta >= 0) == (true_delta >= 0),
            "abs_rel_error": abs(pred_delta - true_delta) / (abs(true_delta) + 1e-6),
            "is_ind": is_ind,
        })
    return results


def summarize(results, label):
    if not results:
        print(f"{label}: no pairs")
        return None
    sign_match_rate = sum(r["sign_match"] for r in results) / len(results)
    mean_abs_rel_error = sum(r["abs_rel_error"] for r in results) / len(results)
    median_abs_rel_error = sorted(r["abs_rel_error"] for r in results)[len(results) // 2]
    print(
        f"{label}: n={len(results)} sign_match_rate={sign_match_rate:.4f} "
        f"mean_abs_rel_error={mean_abs_rel_error:.4f} median_abs_rel_error={median_abs_rel_error:.4f}"
    )
    return {
        "n": len(results), "sign_match_rate": sign_match_rate,
        "mean_abs_rel_error": mean_abs_rel_error, "median_abs_rel_error": median_abs_rel_error,
    }


@torch.no_grad()
def validate_against_trans_rmse(model, graph_assets, device, split_seed):
    """Lighter-weight validation than eval_delta_accuracy.py's --validate
    (no second implementation to cross-check here, by design), but still
    worth a basic sanity pass: recompute Trans RMSE and print it so it can
    be eyeballed against this checkpoint's own originally-reported number
    before trusting the delta-accuracy numbers that follow."""
    import random
    from dataset import VAL_RATIO_IN_TRAIN_KERNELS, TEST_RATIO_IN_TRAIN_KERNELS

    kernels = list(graph_assets.keys())
    train_kernels = [k for k in kernels if k not in IND_TEST_KERNELS]
    trans_records = []
    rng = random.Random(split_seed)
    for kernel in train_kernels:
        records = build_records_for_kernel(HLSYN_DESIGNS_DIR, kernel, task="regression")
        idx = list(range(len(records)))
        rng.shuffle(idx)
        n = len(idx)
        n_val = int(n * VAL_RATIO_IN_TRAIN_KERNELS)
        n_test = int(n * TEST_RATIO_IN_TRAIN_KERNELS)
        trans_records.extend(records[i] for i in idx[n_val:n_val + n_test])

    sq_err, n = 0.0, 0
    for rec in trans_records:
        ds = LazyHarpDataset([rec], {rec.kernel: graph_assets[rec.kernel]})
        pred = predict_perf_log2(model, ds[0], device)
        true = rec.y[0, 0].item()
        sq_err += (pred - true) ** 2
        n += 1
    rmse = math.sqrt(sq_err / n) if n else None
    print(f"VALIDATION -- recomputed Trans perf RMSE (log2-space): {rmse:.6f} (n={n}) -- eyeball against this checkpoint's own reported Trans number before trusting the delta-accuracy results below.")
    return rmse


def harp_forward_fn(model, batch, device):
    """Matches harp_train.py's harp_forward_fn exactly -- needed as this
    script's own forward_fn for eval_utils.fine_tune (HARPNet's forward
    signature isn't the plain GNN_DSE_2L (x, edge_index, edge_attr, batch)
    signature eval_utils.default_forward_fn assumes)."""
    batch = batch.to(device)
    out = model(
        batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.context_mask, batch.scope_mask,
        batch.pragma_vec, pragma_mask=batch.pragma_mask, pragmas=batch.pragmas, block_mask=batch.block_mask,
        x_struct=getattr(batch, "x_struct", None),
    )
    return out, batch.y


def adapt_and_evaluate_delta_accuracy(checkpoint_path, pairs_path, device, hidden=None, block_moe=None, block_moe_num_experts=None, ii_estimate=None):
    """HARP-family counterpart to eval_delta_accuracy.py's function of the
    same name -- see that docstring for the full rationale (finding #1's
    zero-shot-vs-few-shot distinction, applied to delta-accuracy)."""
    model, graph_assets, encoders, cfg = load_harp_model_and_assets(
        checkpoint_path, device, hidden=hidden, block_moe=block_moe,
        block_moe_num_experts=block_moe_num_experts, ii_estimate=ii_estimate,
    )
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    in_dim = next(iter(graph_assets.values())).x.shape[1]

    _, _, splits = build_harp_dataset(split_seed=cfg["split_seed"], ii_estimate=cfg["ii_estimate"])
    ind_dataset = splits["ind_test"]

    def model_factory():
        return HARPNet(
            in_dim=in_dim, edge_dim=encoders.edge_dim, targets=["perf", "util-LUT", "util-FF", "util-DSP", "util-BRAM"],
            hidden=cfg["hidden"], separate_T=cfg["separate_T"], gae_T=cfg["gae_T"], block_moe=cfg["block_moe"],
            block_moe_num_experts=cfg["block_moe_num_experts"], ii_estimate=cfg["ii_estimate"],
        ).to(device)

    by_kernel = {}
    for i, rec in enumerate(ind_dataset.records):
        by_kernel.setdefault(rec.kernel, []).append(i)

    with open(pairs_path) as f:
        all_pairs = json.load(f)

    before_results, after_results = [], []
    per_kernel = {}
    for kernel in sorted(IND_TEST_KERNELS):
        idxs = by_kernel.get(kernel, [])
        if not idxs or kernel not in all_pairs:
            continue
        rng = random.Random(123)  # matches eval_utils.run_adaptation_protocol exactly
        idxs_shuffled = idxs[:]
        rng.shuffle(idxs_shuffled)
        n_holdout = int(len(idxs_shuffled) * TEST_HOLDOUT_RATIO)
        holdout_idxs = set(idxs_shuffled[:n_holdout])
        pool_idxs = idxs_shuffled[n_holdout:]

        by_key = {point_key(ind_dataset.records[i].point): i for i in idxs}
        eligible = []
        for pair in all_pairs[kernel]["pairs"]:
            true_delta = pair.get("delta_perf_log2")
            if true_delta is None:
                continue
            fi, ti = by_key.get(point_key(pair["from_point"])), by_key.get(point_key(pair["to_point"]))
            if fi in holdout_idxs and ti in holdout_idxs:
                eligible.append((fi, ti, true_delta))
        if not eligible:
            continue

        model.load_state_dict(best_state)
        kernel_before = []
        for fi, ti, true_delta in eligible:
            pred_from = predict_perf_log2(model, ind_dataset[fi], device)
            pred_to = predict_perf_log2(model, ind_dataset[ti], device)
            kernel_before.append((pred_to - pred_from >= 0) == (true_delta >= 0))

        kernel_after_repeats = []
        for repeat in range(REPEAT_TIMES):
            rep_rng = random.Random(repeat)
            adapt_idxs = rep_rng.sample(pool_idxs, ADAPTATION_NUM_DP)
            adapt_subset = Subset(ind_dataset, adapt_idxs)
            adapted_model = fine_tune(
                model_factory, best_state, adapt_subset, device,
                lr=ADAPT_LR, weight_decay=ADAPT_WEIGHT_DECAY, num_mini_epochs=NUM_MINI_EPOCHS, forward_fn=harp_forward_fn,
            )
            repeat_matches = []
            for fi, ti, true_delta in eligible:
                pred_from = predict_perf_log2(adapted_model, ind_dataset[fi], device)
                pred_to = predict_perf_log2(adapted_model, ind_dataset[ti], device)
                repeat_matches.append((pred_to - pred_from >= 0) == (true_delta >= 0))
            kernel_after_repeats.append(sum(repeat_matches) / len(repeat_matches))

        before_rate = sum(kernel_before) / len(kernel_before)
        after_rate = sum(kernel_after_repeats) / len(kernel_after_repeats)
        per_kernel[kernel] = {"n_eligible_pairs": len(eligible), "before_adaptation_sign_match": before_rate, "after_adaptation_sign_match": after_rate}
        print(f"{kernel}: n_eligible_pairs={len(eligible)} before_adaptation={before_rate:.4f} after_adaptation={after_rate:.4f}")
        before_results.extend(kernel_before)
        after_results.append(after_rate)

    overall_before = sum(before_results) / len(before_results) if before_results else None
    overall_after_macro = sum(after_results) / len(after_results) if after_results else None
    print(f"\nOVERALL (pooled, micro) zero-shot before_adaptation sign-match: {overall_before}")
    print(f"OVERALL (macro, per-kernel mean) after_adaptation sign-match: {overall_after_macro}")
    return {"per_kernel": per_kernel, "overall_before_adaptation_micro": overall_before, "overall_after_adaptation_macro": overall_after_macro}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--pairs", default=DEFAULT_PAIRS_PATH)
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--dump_raw", default=None,
        help="also write every per-pair result (not just aggregated summaries) to this path, as "
             "{'raw_pairs': [...]} -- needed for magnitude-stratified analysis (analyze_delta_results.py).",
    )
    ap.add_argument("--validate", action="store_true")
    ap.add_argument(
        "--adapt", action="store_true",
        help="run the few-shot-adapted delta-accuracy check instead of the zero-shot pairs eval -- "
             "see eval_delta_accuracy.py's --adapt / adapt_and_evaluate_delta_accuracy for the rationale.",
    )
    ap.add_argument(
        "--hidden", type=int, default=None,
        help="explicit override, required for any checkpoint trained before the harp_train.py args-saving fix "
             "(2026-12-13) -- those have no stored config to self-detect from. See load_harp_model_and_assets.",
    )
    ap.add_argument("--block_moe", action="store_true", default=None)
    ap.add_argument("--block_moe_num_experts", type=int, default=None)
    ap.add_argument("--ii_estimate", action="store_true", default=None)
    ap.add_argument("--split_seed", type=int, default=123, help="also needed explicitly for pre-fix checkpoints")
    args = ap.parse_args()

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"device: {device}")

    if args.adapt:
        result = adapt_and_evaluate_delta_accuracy(
            args.checkpoint, args.pairs, device, hidden=args.hidden, block_moe=args.block_moe,
            block_moe_num_experts=args.block_moe_num_experts, ii_estimate=args.ii_estimate,
        )
        if args.out:
            with open(args.out, "w") as f:
                json.dump(result, f, indent=2)
            print(f"written to {args.out}")
        return

    model, graph_assets, encoders, _cfg = load_harp_model_and_assets(
        args.checkpoint, device, hidden=args.hidden, block_moe=args.block_moe,
        block_moe_num_experts=args.block_moe_num_experts, ii_estimate=args.ii_estimate,
    )

    if args.validate:
        validate_against_trans_rmse(model, graph_assets, device, args.split_seed)
        return

    with open(args.pairs) as f:
        all_pairs = json.load(f)

    trans_results, ind_results = [], []
    per_kernel_summary = {}
    for kernel, kernel_data in all_pairs.items():
        pairs = kernel_data["pairs"]
        if kernel not in graph_assets or not pairs:
            continue
        is_ind = kernel in IND_TEST_KERNELS
        results = evaluate_kernel(kernel, pairs, model, graph_assets[kernel], device, is_ind)
        per_kernel_summary[kernel] = summarize(results, kernel)
        if is_ind:
            ind_results.extend(results)
        else:
            trans_results.extend(results)

    print()
    overall_trans = summarize(trans_results, "OVERALL Trans-kernel pairs")
    overall_ind = summarize(ind_results, "OVERALL Ind-kernel (unseen) pairs")

    if args.out:
        with open(args.out, "w") as f:
            json.dump({"overall_trans": overall_trans, "overall_ind": overall_ind, "per_kernel": per_kernel_summary}, f, indent=2)
        print(f"written to {args.out}")

    if args.dump_raw:
        with open(args.dump_raw, "w") as f:
            json.dump({"raw_pairs": trans_results + ind_results}, f)
        print(f"raw per-pair results written to {args.dump_raw}")


if __name__ == "__main__":
    main()
