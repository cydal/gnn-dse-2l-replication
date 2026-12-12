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
import json
import math
import os
import sys

import torch
from torch_geometric.data import Data, Batch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # code/gnn_dse

from dataset import (  # noqa: E402
    IND_TEST_KERNELS, REGRESSION_TARGETS, build_records_for_kernel, fit_encoders, build_graph_assets,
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

    model.load_state_dict(ckpt["best_state"])
    model.eval()
    print(
        f"loaded checkpoint config: structural_features={structural_features} "
        f"critical_path_feature={critical_path_feature} ii_estimate_feature={ii_estimate_feature} "
        f"decoupled_feature={decoupled_feature!r} typed_edges={typed_edges} -> in_dim={in_dim} edge_dim={edge_dim}"
    )
    return model, graph_assets, encoders, decoupled_feature is not None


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


def evaluate_kernel(kernel, pairs, model, assets, encoders, device, needs_struct):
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
            "pragma_dim": pair["pragma_dim"],
            "pred_delta": pred_delta,
            "true_delta": true_delta,
            "sign_match": (pred_delta >= 0) == (true_delta >= 0),
            "abs_rel_error": abs(pred_delta - true_delta) / (abs(true_delta) + 1e-6),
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="path to a train.py-produced checkpoint (.pt) with 'best_state'")
    ap.add_argument("--pairs", default=DEFAULT_PAIRS_PATH)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"device: {device}")

    with open(args.pairs) as f:
        all_pairs = json.load(f)

    model, graph_assets, encoders, needs_struct = load_model_and_assets(args.checkpoint, device)

    trans_results, ind_results = [], []
    per_kernel_summary = {}
    for kernel, kernel_data in all_pairs.items():
        pairs = kernel_data["pairs"]
        if kernel not in graph_assets or not pairs:
            continue
        results = evaluate_kernel(kernel, pairs, model, graph_assets[kernel], encoders, device, needs_struct)
        per_kernel_summary[kernel] = summarize(results, kernel)
        if kernel in IND_TEST_KERNELS:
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


if __name__ == "__main__":
    main()
