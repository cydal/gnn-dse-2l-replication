"""Phase 2: evaluate delta-accuracy on the mined single-pragma-edit pairs
(phase2/mine_pragma_pairs.py's output) -- the actual point of Phase 2 per
chip-dse-research-plan.md section 8: does a model's *predicted* change
between two configs match the *real* change, not just whether its
absolute predictions are individually close.

For each mined pair (kernel, from_point, to_point, ground-truth delta),
runs BOTH endpoints through a trained model, takes the predicted delta
in the SAME transformed target space the model is trained on
(log2(1e7/perf)/2 -- comparing in this space, not raw perf, avoids
back-transform noise and matches what the model actually optimizes),
and reports:
  - sign-agreement rate: does predicted delta have the same sign as
    ground truth?
  - magnitude relative error: |pred_delta - true_delta| / (|true_delta| + eps)

Reported overall, split by Trans-kernel vs Ind-kernel pairs (the actual
point: does delta-accuracy hold up on unseen kernel structure the way
absolute accuracy doesn't), and per-kernel for fdtd-2d/gemm-ncubed
specifically (same reporting discipline as every other result in this
project since the root-cause finding).

Reuses existing graph-construction code (build_node_matrix,
build_graph_assets / harp's LazyHarpDataset construction) directly --
does not reimplement feature engineering.
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys

import torch
from torch.utils.data import Subset
from torch_geometric.data import Data, Batch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # code/gnn_dse

from eval_utils import (  # noqa: E402
    fine_tune, TEST_HOLDOUT_RATIO, ADAPTATION_NUM_DP, NUM_MINI_EPOCHS, REPEAT_TIMES, ADAPT_LR, ADAPT_WEIGHT_DECAY,
)
from dataset import (  # noqa: E402
    IND_TEST_KERNELS, REGRESSION_TARGETS, build_records_for_kernel, fit_encoders, build_graph_assets, build_dataset,
)
from features import build_node_matrix, TYPED_EDGE_DIM  # noqa: E402
from model import GNN_DSE_2L, GNN_DSE_2L_DecoupledStruct  # noqa: E402
from graphs import kernel_names  # noqa: E402

# Flags this script knows how to self-configure from a checkpoint's stored
# args (train.py saves vars(args) into every checkpoint). Anything else
# (learned_embeddings, pretrained_encoder, joint_vicreg/ema/sigreg aux) is
# refused explicitly rather than silently mishandled -- see
# model_and_dataset_kwargs_from_ckpt_args below.
SUPPORTED_FLAGS = {
    "structural_features", "critical_path_feature", "ii_estimate_feature", "decoupled_feature", "typed_edges",
}

GNN_DSE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.path.join(GNN_DSE_DIR, "..", "..", "data", "data")
HLSYN_DESIGNS_DIR = os.path.join(DATA_ROOT, "designs", "v18")
HLSYN_GRAPHS_DIR = os.path.join(DATA_ROOT, "graphs")
DEFAULT_PAIRS_PATH = os.path.join(GNN_DSE_DIR, "..", "..", "notes", "pragma_pairs_v18.json")

PERF_LOG2_NORMALIZER = 1e7


def perf_to_log2(perf):
    if perf is None or perf <= 0:
        return None
    return math.log2(PERF_LOG2_NORMALIZER / perf) / 2


def point_key(point):
    """Canonical string key for a pragma point dict -- used to match a
    mined pair's endpoint (a raw point dict) to the exact record
    build_records_for_kernel produces for that kernel."""
    return json.dumps(point, sort_keys=True)


def check_supported(ckpt_args):
    """Refuse explicitly rather than silently mis-load. This script does
    not (yet) support learned_embeddings, pretrained_encoder, or the
    joint_vicreg/ema/sigreg auxiliary paths -- extend SUPPORTED_FLAGS +
    the model/kwargs logic below if one of those is actually needed."""
    unsupported = {
        "learned_embeddings": ckpt_args.get("learned_embeddings"),
        "pretrained_encoder": ckpt_args.get("pretrained_encoder"),
        "joint_vicreg_weight": ckpt_args.get("joint_vicreg_weight"),
        "joint_ema_weight": ckpt_args.get("joint_ema_weight"),
        "joint_sigreg_weight": ckpt_args.get("joint_sigreg_weight"),
    }
    active_unsupported = [k for k, v in unsupported.items() if v]
    if active_unsupported:
        raise NotImplementedError(
            f"checkpoint was trained with unsupported flag(s) {active_unsupported!r} -- "
            "this script doesn't know how to reconstruct that model/dataset config. "
            "Extend SUPPORTED_FLAGS and the loading logic if this checkpoint is actually needed."
        )


def load_model_and_assets(checkpoint_path, device):
    """Self-configures from the checkpoint's own stored args (train.py
    saves vars(args) into every checkpoint) -- does NOT assume "plain
    defaults". There are a dozen+ differently-configured checkpoints on
    S3 (structural_features, decoupled_feature, typed_edges, etc.) with
    no reliable way to tell them apart by filename alone; guessing caused
    a real in_dim mismatch crash here (161 vs 150) on the first attempt."""
    ckpt = torch.load(checkpoint_path, map_location=device)
    ckpt_args = ckpt.get("args", {})
    check_supported(ckpt_args)

    structural_features = bool(ckpt_args.get("structural_features"))
    critical_path_feature = bool(ckpt_args.get("critical_path_feature"))
    ii_estimate_feature = bool(ckpt_args.get("ii_estimate_feature"))
    decoupled_feature = ckpt_args.get("decoupled_feature")
    typed_edges = bool(ckpt_args.get("typed_edges"))

    kernels = kernel_names(HLSYN_DESIGNS_DIR)
    encoders, graph_cache = fit_encoders(HLSYN_GRAPHS_DIR, kernels)
    graph_assets = build_graph_assets(
        HLSYN_GRAPHS_DIR, kernels, encoders, graph_cache,
        structural_features=structural_features, typed_edges=typed_edges,
        critical_path_feature=critical_path_feature, ii_estimate_feature=ii_estimate_feature,
        decoupled_feature=decoupled_feature,
    )

    extra_node_dims = (3 if structural_features else 0) + (1 if critical_path_feature else 0) + (1 if ii_estimate_feature else 0)
    in_dim = encoders.node_dim + extra_node_dims
    edge_dim = encoders.edge_dim + (TYPED_EDGE_DIM if typed_edges else 0)

    if decoupled_feature:
        model = GNN_DSE_2L_DecoupledStruct(
            in_dim=encoders.node_dim, edge_dim=edge_dim, targets=REGRESSION_TARGETS, struct_dim=1,
        ).to(device)
    else:
        model = GNN_DSE_2L(in_dim=in_dim, edge_dim=edge_dim, targets=REGRESSION_TARGETS).to(device)

    # Two checkpoint formats exist in this project's S3 cache, with two
    # separate histories: the periodic-checkpoint format (key "best_state",
    # cache/ckpt_*.pt, can be silently overwritten by a LATER untagged run --
    # confirmed to have happened: cache/ckpt_regression_seed123.pt is NOT
    # the Phase 1 baseline, it's whatever later untagged run overwrote it)
    # and the final-best-model format (key "model_state",
    # notes/best_model_*.pt, one save at the end of a run, not reused as a
    # mid-training cache slot). Support both explicitly rather than
    # guessing which one a given path is.
    state_dict = ckpt.get("best_state") or ckpt.get("model_state")
    if state_dict is None:
        raise ValueError(f"checkpoint at {checkpoint_path} has neither 'best_state' nor 'model_state' key")
    model.load_state_dict(state_dict)
    model.eval()
    print(
        f"loaded checkpoint config: structural_features={structural_features} "
        f"critical_path_feature={critical_path_feature} ii_estimate_feature={ii_estimate_feature} "
        f"decoupled_feature={decoupled_feature!r} typed_edges={typed_edges} -> in_dim={in_dim} edge_dim={edge_dim}"
    )
    return model, graph_assets, encoders, decoupled_feature is not None, ckpt_args


@torch.no_grad()
def rmse_on_records(model, records, graph_assets, encoders, device, needs_struct, via="own"):
    """Two independent ways to compute RMSE on the same records, so they
    can be cross-checked against each other:
      via="own":      this script's own build_data_for_record path.
      via="official": dataset.py's LazyDesignPointDataset.__getitem__ path
                      (the one train.py itself uses) -- requires records
                      and graph_assets produced by build_dataset, not this
                      script's own build_graph_assets call.
    If both agree, this script's hand-rolled feature construction is
    faithful to the trusted pipeline, not just "doesn't crash"."""
    from dataset import LazyDesignPointDataset
    sq_err, n = 0.0, 0
    for rec in records:
        assets = graph_assets[rec.kernel]
        if via == "own":
            data = build_data_for_record(rec, assets, encoders, needs_struct)
        else:
            ds = LazyDesignPointDataset([rec], {rec.kernel: assets}, encoders)
            data = ds[0]
        pred = predict_perf_log2(model, data, device, needs_struct)
        true = rec.y[0, 0].item()
        sq_err += (pred - true) ** 2
        n += 1
    return math.sqrt(sq_err / n) if n else None


def validate_against_official_pipeline(checkpoint_path, device):
    """The correctness check: recompute Trans RMSE for this checkpoint via
    BOTH this script's own feature construction AND the project's already-
    trusted LazyDesignPointDataset pipeline, on the identical held-out
    records. They should match closely. Also prints the raw numbers so
    they can be eyeballed against a checkpoint's known/previously-reported
    Trans RMSE, if one exists (e.g. the Phase 1 baseline's known
    ~0.786-0.79)."""
    model, own_graph_assets, encoders, needs_struct, ckpt_args = load_model_and_assets(checkpoint_path, device)
    split_seed = ckpt_args.get("split_seed", 123)

    official_encoders, official_graph_assets, splits = build_dataset(
        HLSYN_DESIGNS_DIR, HLSYN_GRAPHS_DIR, task="regression", split_seed=split_seed, encoders=encoders,
        structural_features=bool(ckpt_args.get("structural_features")),
        typed_edges=bool(ckpt_args.get("typed_edges")),
        critical_path_feature=bool(ckpt_args.get("critical_path_feature")),
        ii_estimate_feature=bool(ckpt_args.get("ii_estimate_feature")),
        decoupled_feature=ckpt_args.get("decoupled_feature"),
    )
    trans_records = splits["trans_test"].records

    rmse_official = rmse_on_records(model, trans_records, official_graph_assets, official_encoders, device, needs_struct, via="official")
    rmse_own = rmse_on_records(model, trans_records, own_graph_assets, encoders, device, needs_struct, via="own")
    print(f"VALIDATION -- Trans perf RMSE (log2-space): official_pipeline={rmse_official:.6f} this_script={rmse_own:.6f} diff={abs(rmse_official - rmse_own):.6f}")
    if abs(rmse_official - rmse_own) > 1e-4:
        print("WARNING: mismatch exceeds floating-point tolerance -- this script's feature construction likely diverges from the trusted pipeline somewhere. Do not trust delta-accuracy results from this checkpoint until resolved.")
    else:
        print("OK: this script's feature construction matches the trusted pipeline to floating-point precision.")
    return rmse_official, rmse_own


def build_data_for_record(rec, assets, encoders, needs_struct):
    x = build_node_matrix(assets.node_ids, assets.node_index, assets.static, assets.pragma_nodes, rec.point, encoders)
    data = Data(x=torch.from_numpy(x), edge_index=assets.edge_index, edge_attr=assets.edge_attr)
    if needs_struct:
        data.x_struct = torch.from_numpy(assets.struct_static.astype("float32"))
    return data


@torch.no_grad()
def predict_perf_log2(model, data, device, needs_struct):
    batch = Batch.from_data_list([data]).to(device)
    if needs_struct:
        out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.x_struct)
    else:
        out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
    return out["perf"].item()


def evaluate_kernel(kernel, pairs, model, assets, encoders, device, needs_struct, is_ind):
    """Returns list of per-pair dicts with predicted + true deltas."""
    records = build_records_for_kernel(HLSYN_DESIGNS_DIR, kernel, task="regression")
    by_key = {point_key(r.point): r for r in records}

    results = []
    for pair in pairs:
        from_rec = by_key.get(point_key(pair["from_point"]))
        to_rec = by_key.get(point_key(pair["to_point"]))
        if from_rec is None or to_rec is None:
            continue  # shouldn't happen -- mined pairs come from the same regression-eligible filter
        from_data = build_data_for_record(from_rec, assets, encoders, needs_struct)
        to_data = build_data_for_record(to_rec, assets, encoders, needs_struct)
        pred_from = predict_perf_log2(model, from_data, device, needs_struct)
        pred_to = predict_perf_log2(model, to_data, device, needs_struct)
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
            "pred_from": pred_from, "pred_to": pred_to,
            "from_key": hashlib.md5(point_key(pair["from_point"]).encode()).hexdigest()[:12],
            "to_key": hashlib.md5(point_key(pair["to_point"]).encode()).hexdigest()[:12],
            "from_perf": pair.get("from_perf"), "to_perf": pair.get("to_perf"),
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


def _struct_forward_fn(model, batch, device):
    batch = batch.to(device)
    out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.x_struct)
    return out, batch.y


def _plain_forward_fn(model, batch, device):
    batch = batch.to(device)
    out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
    return out, batch.y


def adapt_and_evaluate_delta_accuracy(checkpoint_path, pairs_path, device):
    """The non-zero-shot check: the project's own absolute-accuracy Ind
    numbers are reported AFTER a per-kernel few-shot adaptation step
    (eval_utils.run_adaptation_protocol -- see finding #1), but the
    delta-accuracy sweep so far evaluated pairs on the raw, un-adapted
    best_state, a genuinely zero-shot protocol. This reuses
    eval_utils.fine_tune (the exact same adaptation code, not a
    reimplementation) to check whether a small amount of real adaptation
    data from an unseen kernel also unlocks correct pragma-edit-direction
    prediction for that kernel -- same 20-point/10-mini-epoch/5-repeat
    budget as the absolute-accuracy protocol, for a fair comparison.

    Only evaluates pairs whose BOTH endpoints fall in the kernel's fixed
    30% holdout split (same split eval_utils uses) -- these are never
    used for adaptation, in any repeat, so before vs. after is a fair
    comparison on the identical pair set."""
    model, graph_assets, encoders, needs_struct, ckpt_args = load_model_and_assets(checkpoint_path, device)
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    split_seed = ckpt_args.get("split_seed", 123)
    decoupled_feature = ckpt_args.get("decoupled_feature")
    extra_node_dims = (
        (3 if ckpt_args.get("structural_features") else 0)
        + (1 if ckpt_args.get("critical_path_feature") else 0)
        + (1 if ckpt_args.get("ii_estimate_feature") else 0)
    )

    _, official_graph_assets, splits = build_dataset(
        HLSYN_DESIGNS_DIR, HLSYN_GRAPHS_DIR, task="regression", split_seed=split_seed, encoders=encoders,
        structural_features=bool(ckpt_args.get("structural_features")),
        typed_edges=bool(ckpt_args.get("typed_edges")),
        critical_path_feature=bool(ckpt_args.get("critical_path_feature")),
        ii_estimate_feature=bool(ckpt_args.get("ii_estimate_feature")),
        decoupled_feature=decoupled_feature,
    )
    ind_dataset = splits["ind_test"]
    edge_dim = encoders.edge_dim + (TYPED_EDGE_DIM if ckpt_args.get("typed_edges") else 0)

    def model_factory():
        if decoupled_feature:
            from model import GNN_DSE_2L_DecoupledStruct

            return GNN_DSE_2L_DecoupledStruct(
                in_dim=encoders.node_dim, edge_dim=edge_dim, targets=REGRESSION_TARGETS, struct_dim=1,
            ).to(device)
        from model import GNN_DSE_2L

        return GNN_DSE_2L(in_dim=encoders.node_dim + extra_node_dims, edge_dim=edge_dim, targets=REGRESSION_TARGETS).to(device)

    forward_fn = _struct_forward_fn if needs_struct else _plain_forward_fn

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
            pred_from = predict_perf_log2(model, ind_dataset[fi], device, needs_struct)
            pred_to = predict_perf_log2(model, ind_dataset[ti], device, needs_struct)
            kernel_before.append((pred_to - pred_from >= 0) == (true_delta >= 0))

        kernel_after_repeats = []
        for repeat in range(REPEAT_TIMES):
            rep_rng = random.Random(repeat)
            adapt_idxs = rep_rng.sample(pool_idxs, ADAPTATION_NUM_DP)
            adapt_subset = Subset(ind_dataset, adapt_idxs)
            adapted_model = fine_tune(
                model_factory, best_state, adapt_subset, device,
                lr=ADAPT_LR, weight_decay=ADAPT_WEIGHT_DECAY, num_mini_epochs=NUM_MINI_EPOCHS, forward_fn=forward_fn,
            )
            repeat_matches = []
            for fi, ti, true_delta in eligible:
                pred_from = predict_perf_log2(adapted_model, ind_dataset[fi], device, needs_struct)
                pred_to = predict_perf_log2(adapted_model, ind_dataset[ti], device, needs_struct)
                repeat_matches.append((pred_to - pred_from >= 0) == (true_delta >= 0))
            kernel_after_repeats.append(sum(repeat_matches) / len(repeat_matches))

        before_rate = sum(kernel_before) / len(kernel_before)
        after_rate = sum(kernel_after_repeats) / len(kernel_after_repeats)
        per_kernel[kernel] = {"n_eligible_pairs": len(eligible), "before_adaptation_sign_match": before_rate, "after_adaptation_sign_match": after_rate}
        print(f"{kernel}: n_eligible_pairs={len(eligible)} before_adaptation={before_rate:.4f} after_adaptation={after_rate:.4f}")
        before_results.extend(kernel_before)
        after_results.append(after_rate)  # macro -- each kernel contributes one (already repeat-averaged) number

    overall_before = sum(before_results) / len(before_results) if before_results else None
    overall_after_macro = sum(after_results) / len(after_results) if after_results else None
    print(f"\nOVERALL (pooled, micro) zero-shot before_adaptation sign-match: {overall_before}")
    print(f"OVERALL (macro, per-kernel mean) after_adaptation sign-match: {overall_after_macro}")
    return {"per_kernel": per_kernel, "overall_before_adaptation_micro": overall_before, "overall_after_adaptation_macro": overall_after_macro}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="path to a train.py-produced checkpoint (.pt), either format ('best_state' or 'model_state')")
    ap.add_argument("--pairs", default=DEFAULT_PAIRS_PATH)
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--dump_raw", default=None,
        help="also write every per-pair result (not just aggregated summaries) to this path, as "
             "{'raw_pairs': [...]} -- needed for magnitude-stratified analysis (analyze_delta_results.py).",
    )
    ap.add_argument(
        "--validate", action="store_true",
        help="cross-check this script's feature construction against the trusted LazyDesignPointDataset "
             "pipeline on the official Trans split before running any delta-accuracy evaluation. Exits "
             "after validation -- doesn't run the pairs evaluation in the same invocation.",
    )
    ap.add_argument(
        "--adapt", action="store_true",
        help="run the few-shot-adapted delta-accuracy check instead of the zero-shot pairs eval: "
             "per Ind kernel, fine-tune on 20 real points from that kernel (same budget as "
             "eval_utils.run_adaptation_protocol, 5 repeats averaged), then re-evaluate the mined "
             "pairs whose endpoints are in that kernel's held-out 30% -- see "
             "adapt_and_evaluate_delta_accuracy's docstring for why this check matters (finding #1's "
             "zero-shot-vs-few-shot distinction, applied to delta-accuracy). Exits after, like --validate.",
    )
    args = ap.parse_args()

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"device: {device}")

    if args.validate:
        validate_against_official_pipeline(args.checkpoint, device)
        return

    if args.adapt:
        result = adapt_and_evaluate_delta_accuracy(args.checkpoint, args.pairs, device)
        if args.out:
            with open(args.out, "w") as f:
                json.dump(result, f, indent=2)
            print(f"written to {args.out}")
        return

    with open(args.pairs) as f:
        all_pairs = json.load(f)

    model, graph_assets, encoders, needs_struct, _ckpt_args = load_model_and_assets(args.checkpoint, device)

    trans_results, ind_results = [], []
    per_kernel_summary = {}
    for kernel, kernel_data in all_pairs.items():
        pairs = kernel_data["pairs"]
        if kernel not in graph_assets or not pairs:
            continue
        is_ind = kernel in IND_TEST_KERNELS
        results = evaluate_kernel(kernel, pairs, model, graph_assets[kernel], encoders, device, needs_struct, is_ind)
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
            json.dump({
                "overall_trans": overall_trans, "overall_ind": overall_ind,
                "per_kernel": per_kernel_summary,
            }, f, indent=2)
        print(f"written to {args.out}")

    if args.dump_raw:
        with open(args.dump_raw, "w") as f:
            json.dump({"raw_pairs": trans_results + ind_results}, f)
        print(f"raw per-pair results written to {args.dump_raw}")


if __name__ == "__main__":
    main()
