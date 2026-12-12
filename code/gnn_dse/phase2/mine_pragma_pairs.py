"""Phase 2 data engineering: mine single-pragma-edit pairs from HLSyn's
design-point JSONs, per `combined-approaches-run-spec.md`'s sibling doc
`chip-dse-research-plan.md` section 8's delta-accuracy framing.

A "pair" is two design points for the SAME kernel whose `point` dicts are
identical except in exactly one pragma dimension. This gives a real
before/after with a real ground-truth delta (perf and resource
utilization), for the intervention-correctness study: does a model's
*predicted* delta between the two configs match the *real* delta, not
just whether its absolute predictions are individually close.

Algorithm: for each pragma dimension d, group valid design points by
their "signature" (all OTHER dimensions' values, as a sorted tuple).
Any two points in the same signature-group necessarily differ only in
dimension d (by construction) -- this avoids O(n^2) pairwise comparison
across a design space that can have up to ~3M points for some kernels
(2mm has 812 in this local v18 copy; other kernels are much larger).

Scope for this first pass (deliberately, see chip-dse-research-plan.md
section 8's open risks list): only VALID-to-VALID pairs. A valid point
has real perf/res_util; an invalid point's perf/res_util are
placeholders (0 / false), not a real measurement, so a "delta" against
an invalid point isn't a meaningful ground-truth quantity for the core
delta-accuracy metric. Valid->invalid transitions (i.e. a single pragma
edit that makes a previously-valid design infeasible) are counted and
reported separately as a diagnostic, not included in the core pairs
output -- that's a different, also-interesting question (does the model
predict infeasibility) but out of scope for this pass.

No torch/heavy deps -- pure stdlib, runs anywhere.
"""
import argparse
import itertools
import json
import math
import os
from collections import defaultdict

DEFAULT_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data", "data", "designs", "v18")
RESOURCE_KEYS = ["util-BRAM", "util-DSP", "util-LUT", "util-FF"]


def load_kernel(path):
    with open(path) as f:
        raw = json.load(f)
    return list(raw.values())  # the outer dict keys are a redundant config-string encoding of `point`


def pragma_dims(points):
    """All pragma dimension names observed across this kernel's design points."""
    dims = set()
    for p in points:
        dims.update(p["point"].keys())
    return sorted(dims)


def signature_without(point_dict, dims, exclude_dim):
    return tuple(point_dict[d] for d in dims if d != exclude_dim)


def is_regression_eligible(p):
    """Matches the training pipeline's own filter (dataset.py/train.py),
    NOT the dataset's own `valid` field -- confirmed earlier in this
    project that the reference code never reads `valid` for the
    regression task. The actual filter: non-empty `point` dict and
    perf >= 100. Some points with valid=True still fail this (perf < 100
    or 0), which is what a naive `valid`-only filter here first caught."""
    return bool(p.get("point")) and p.get("perf", 0) >= 100


def mine_kernel(points, dims):
    """Returns (pairs, valid_to_invalid_count) for one kernel.

    pairs: list of dicts, each a single-pragma-edit pair with both
    endpoints' full state and the computed ground-truth deltas.
    """
    valid_points = [p for p in points if is_regression_eligible(p)]
    pairs = []
    seen_pairs = set()  # (idx_a, idx_b) with idx_a < idx_b in the valid_points list, dedup across dims in case >1 dim differs by coincidence (shouldn't happen by construction, but guard anyway)

    for dim in dims:
        groups = defaultdict(list)
        for i, p in enumerate(valid_points):
            if dim not in p["point"]:
                continue
            sig = signature_without(p["point"], dims, dim)
            groups[sig].append(i)

        for idxs in groups.values():
            if len(idxs) < 2:
                continue
            for i, j in itertools.combinations(idxs, 2):
                key = (min(i, j), max(i, j))
                if key in seen_pairs:
                    continue
                a, b = valid_points[i], valid_points[j]
                if a["point"][dim] == b["point"][dim]:
                    continue  # identical point, not actually a pair (can happen if duplicate design points exist)
                seen_pairs.add(key)
                pairs.append(build_pair_record(a, b, dim))

    # Diagnostic only, not part of the core pairs output (see module docstring).
    eligibility_transitions = count_eligibility_transitions(points, dims)

    return pairs, eligibility_transitions


def build_pair_record(a, b, dim):
    delta_perf = b["perf"] - a["perf"]
    # Same log2 transform as the training pipeline's target (train.py/dataset.py):
    # y = log2(1e7 / perf) / 2. Delta in this transformed space, not just raw perf,
    # is the quantity a model actually predicts and should be checked against.
    delta_perf_log2 = log2_transform(b["perf"]) - log2_transform(a["perf"])
    delta_res = {k: b["res_util"][k] - a["res_util"][k] for k in RESOURCE_KEYS}
    return {
        "pragma_dim": dim,
        "from_value": a["point"][dim],
        "to_value": b["point"][dim],
        "from_point": a["point"],
        "to_point": b["point"],
        "from_perf": a["perf"],
        "to_perf": b["perf"],
        "delta_perf": delta_perf,
        "delta_perf_log2": delta_perf_log2,
        "from_res_util": {k: a["res_util"][k] for k in RESOURCE_KEYS},
        "to_res_util": {k: b["res_util"][k] for k in RESOURCE_KEYS},
        "delta_res_util": delta_res,
    }


def log2_transform(perf):
    if perf is None or perf <= 0:
        return None
    return math.log2(1e7 / perf) / 2


def count_eligibility_transitions(points, dims):
    """How many single-pragma edits flip a point between regression-eligible
    and not (per is_regression_eligible, not the dataset's raw `valid`
    field) -- diagnostic count only, see module docstring for why this
    isn't in the core pairs output."""
    count = 0
    for dim in dims:
        groups = defaultdict(list)
        for i, p in enumerate(points):
            if dim not in p["point"]:
                continue
            sig = signature_without(p["point"], dims, dim)
            groups[sig].append(i)
        for idxs in groups.values():
            if len(idxs) < 2:
                continue
            for i, j in itertools.combinations(idxs, 2):
                a, b = points[i], points[j]
                if a["point"][dim] == b["point"][dim]:
                    continue
                if is_regression_eligible(a) != is_regression_eligible(b):
                    count += 1
    return count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "notes", "pragma_pairs_v18.json"))
    args = ap.parse_args()

    kernel_files = sorted(f for f in os.listdir(args.data_dir) if f.endswith(".json"))
    all_results = {}
    total_pairs = 0
    total_v2i = 0

    for fname in kernel_files:
        kernel = fname[:-5]
        points = load_kernel(os.path.join(args.data_dir, fname))
        dims = pragma_dims(points)
        pairs, eligibility_transitions = mine_kernel(points, dims)
        n_valid = sum(1 for p in points if is_regression_eligible(p))
        all_results[kernel] = {
            "n_total_points": len(points),
            "n_valid_points": n_valid,
            "n_pragma_dims": len(dims),
            "n_pairs": len(pairs),
            "n_eligibility_transitions": eligibility_transitions,
            "pairs": pairs,
        }
        total_pairs += len(pairs)
        total_v2i += eligibility_transitions
        print(f"{kernel}: {len(points)} points ({n_valid} valid), {len(dims)} pragma dims -> {len(pairs)} single-edit pairs, {eligibility_transitions} eligibility transitions")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(all_results, f)

    print(f"\nTotal: {len(kernel_files)} kernels, {total_pairs} single-pragma-edit pairs, {total_v2i} valid<->invalid transitions (diagnostic only)")
    print(f"Written to {args.out}")


if __name__ == "__main__":
    main()
