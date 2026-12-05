"""Diagnostic (GUIDANCE.md 2026-12-09, step 1): per-pragma-type error
breakdown. No new training -- loads an already-trained checkpoint,
reuses train.py's dataset loading, and asks: for fdtd-2d and
gemm-ncubed specifically (the two kernels with consistently bad Ind
RMSE across every checkpoint this project has ever trained), is
prediction error concentrated in design points that push one
particular pragma category (PARALLEL / TILE / PIPELINE) hard, or is it
uniform across categories? Compared against the other 4 Ind kernels
(pooled) and a sample of Trans-test points, same checkpoint.

Per-design-point pragma categorization: each kernel's gexf graph has a
fixed set of pragma nodes (graphs.load_kernel_graph's pragma_nodes:
(node_id, varname, reduction)); the node's own 'text' attribute is
directly 'PARALLEL'/'TILE'/'PIPELINE' (confirmed by direct inspection,
not guessed). For a given design point (its `point` dict mapping
varname -> raw value), a pragma of type T is "aggressive" if:
  - PARALLEL/TILE: any of that type's variables has an int value > 1
    (a real unrolling/tiling factor, not left at the default/off).
  - PIPELINE: any of that type's variables is NOT the literal 'off'
    (i.e. '', 'flatten', or an int are all "pipelining enabled").
Design points are split into aggressive/non-aggressive per type
independently (not a single dominant-type label per point), and mean
RMSE is compared between the two groups -- this directly answers "is
error concentrated in one category" without an arbitrary tie-break
rule for points that push multiple categories at once.

Usage:
  python diagnose_pragma_breakdown.py --checkpoint ../../notes/best_model_regression_seed123.pt --split_seed 123
"""
import argparse
import collections
import functools
import json
import math
import os
import sys

print = functools.partial(print, flush=True)

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from train import load_or_build_dataset, get_device
from model import GNN_DSE_2L
from dataset import REGRESSION_TARGETS, IND_TEST_KERNELS
from graphs import load_kernel_graph

GRAPHS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "data", "graphs")

FDTD_GEMM = ["fdtd-2d", "gemm-ncubed"]
OTHER_IND = [k for k in IND_TEST_KERNELS if k not in FDTD_GEMM]
PRAGMA_TYPES = ["PARALLEL", "TILE", "PIPELINE"]


def pragma_type_map(kernel):
    """Returns {varname: pragma_type_text} for a kernel, e.g.
    {'__PIPE__L0': 'PIPELINE', '__TILE__L0': 'TILE', ...}."""
    G, pragma_nodes = load_kernel_graph(GRAPHS_DIR, kernel)
    return {varname: G.nodes[node_id].get("text") for node_id, varname, _ in pragma_nodes}


def is_aggressive(ptype, value):
    if ptype in ("PARALLEL", "TILE"):
        return isinstance(value, int) and not isinstance(value, bool) and value > 1
    if ptype == "PIPELINE":
        return value != "off"
    return False


@torch.no_grad()
def collect_per_record(model, dataset, device, kernel_pragma_maps):
    """Returns list of dicts: {kernel, point, perf_sq_err, all_sq_err,
    aggressive: {PARALLEL: bool, TILE: bool, PIPELINE: bool}}."""
    model.eval()
    from torch_geometric.loader import DataLoader

    loader = DataLoader(dataset, batch_size=64, shuffle=False)
    out_records = []
    idx = 0
    for batch in loader:
        bsz = batch.y.size(0)
        y_cpu = batch.y.clone()
        batch_dev = batch.to(device)
        out = model(batch_dev.x, batch_dev.edge_index, batch_dev.edge_attr, batch_dev.batch)
        sq_err_per_target = {}
        for i, t in enumerate(REGRESSION_TARGETS):
            sq_err_per_target[t] = ((out[t].float().cpu() - y_cpu[:, i]) ** 2)
        for b in range(bsz):
            rec = dataset.records[idx]
            pmap = kernel_pragma_maps.get(rec.kernel, {})
            aggressive = {pt: False for pt in PRAGMA_TYPES}
            for varname, value in rec.point.items():
                ptype = pmap.get(varname)
                if ptype in PRAGMA_TYPES and is_aggressive(ptype, value):
                    aggressive[ptype] = True
            perf_sq_err = sq_err_per_target["perf"][b].item()
            all_sq_err = sum(sq_err_per_target[t][b].item() for t in REGRESSION_TARGETS)
            out_records.append({
                "kernel": rec.kernel, "perf_sq_err": perf_sq_err, "all_sq_err": all_sq_err,
                "aggressive": aggressive,
            })
            idx += 1
    return out_records


def summarize_group(records, label):
    if not records:
        print(f"  {label}: n=0, skipping")
        return
    n = len(records)
    perf_rmse = math.sqrt(sum(r["perf_sq_err"] for r in records) / n)
    all_rmse = math.sqrt(sum(r["all_sq_err"] for r in records) / n)
    print(f"  {label}: n={n} perf_rmse={perf_rmse:.4f} all_rmse={all_rmse:.4f}")
    result = {"n": n, "perf_rmse": perf_rmse, "all_rmse": all_rmse, "by_pragma_type": {}}
    for ptype in PRAGMA_TYPES:
        agg = [r for r in records if r["aggressive"][ptype]]
        non_agg = [r for r in records if not r["aggressive"][ptype]]
        agg_rmse = math.sqrt(sum(r["perf_sq_err"] for r in agg) / len(agg)) if agg else float("nan")
        non_agg_rmse = math.sqrt(sum(r["perf_sq_err"] for r in non_agg) / len(non_agg)) if non_agg else float("nan")
        delta = agg_rmse - non_agg_rmse
        print(
            f"    {ptype:<10} aggressive(n={len(agg):<4}) perf_rmse={agg_rmse:.4f}  "
            f"non-aggressive(n={len(non_agg):<4}) perf_rmse={non_agg_rmse:.4f}  delta={delta:+.4f}"
        )
        result["by_pragma_type"][ptype] = {
            "aggressive_n": len(agg), "aggressive_perf_rmse": agg_rmse,
            "non_aggressive_n": len(non_agg), "non_aggressive_perf_rmse": non_agg_rmse,
            "delta": delta,
        }
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split_seed", type=int, default=123)
    ap.add_argument("--trans_sample_size", type=int, default=300)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = get_device()
    encoders, graph_assets, splits = load_or_build_dataset("regression", args.split_seed)
    model = GNN_DSE_2L(in_dim=encoders.node_dim, edge_dim=encoders.edge_dim, targets=REGRESSION_TARGETS).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt.get("model_state", ckpt))
    print(f"loaded {args.checkpoint}")

    all_kernels = FDTD_GEMM + OTHER_IND + sorted(set(r.kernel for r in splits["trans_test"].records))
    kernel_pragma_maps = {k: pragma_type_map(k) for k in all_kernels}

    ind_records = collect_per_record(model, splits["ind_test"], device, kernel_pragma_maps)
    trans_records = collect_per_record(model, splits["trans_test"], device, kernel_pragma_maps)

    import random
    rng = random.Random(0)
    trans_sample = rng.sample(trans_records, min(args.trans_sample_size, len(trans_records)))

    print(f"\n=== checkpoint: {args.checkpoint} (split_seed={args.split_seed}) ===")
    out = {}
    print("\nfdtd-2d + gemm-ncubed (Ind, the two bad kernels):")
    out["fdtd_gemm"] = summarize_group([r for r in ind_records if r["kernel"] in FDTD_GEMM], "fdtd-2d+gemm-ncubed")
    print("\nother 4 Ind kernels (pooled):")
    out["other_ind"] = summarize_group([r for r in ind_records if r["kernel"] in OTHER_IND], "other Ind kernels")
    print(f"\nTrans-test sample (n={len(trans_sample)}):")
    out["trans_sample"] = summarize_group(trans_sample, "Trans sample")

    out_path = args.out or (args.checkpoint + ".pragma_breakdown.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
