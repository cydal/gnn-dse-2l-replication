"""Phase 2: two cheap, no-model-needed/analysis-only follow-ups to the
8-way delta-accuracy sweep (finding #9 in phase1.5-findings-catalog.md):

1. --trivial_baseline: what sign-match rate would a dumb CONSTANT
   predictor get, just from the ground-truth label distribution in
   pragma_pairs_v18.json? No model, no torch -- this is the floor every
   evaluated model's 0.54-0.62 needs to clear to mean anything.
2. --magnitude_stratify: does sign-match rise for large/consequential
   pragma edits vs. stay flat (suggesting the aggregate number is diluted
   by near-zero-true-delta, effectively-noise pairs)? Requires raw
   per-pair results, which eval_delta_accuracy[_harp].py's --dump_raw
   flag writes (not the aggregated-only --out).

Pure stdlib -- no torch -- so this runs locally without needing a GPU
instance, same convention as mine_pragma_pairs.py.

IND_TEST_KERNELS is hardcoded here, not imported from dataset.py (which
pulls in torch) -- kept in sync with dataset.py:55 by hand; if that list
ever changes, update both.
"""
import argparse
import json

IND_TEST_KERNELS = {
    "stencil-3d", "doitgen-red", "gemm-ncubed", "fdtd-2d", "jacobi-2d", "trmm-opt",
}
import os as _os
if _os.environ.get("GNN_DSE_IND_KERNELS"):  # LKO-CV override, same convention as dataset.py
    IND_TEST_KERNELS = {k for k in _os.environ["GNN_DSE_IND_KERNELS"].split(",") if k}


def trivial_baseline_report(pairs_path):
    with open(pairs_path) as f:
        all_pairs = json.load(f)

    trans_signs, ind_signs = [], []
    for kernel, kernel_data in all_pairs.items():
        bucket = ind_signs if kernel in IND_TEST_KERNELS else trans_signs
        for pair in kernel_data["pairs"]:
            true_delta = pair.get("delta_perf_log2")
            if true_delta is None:
                continue
            bucket.append(true_delta >= 0)

    def report(signs, label):
        n = len(signs)
        if n == 0:
            print(f"{label}: no pairs")
            return None
        frac_pos = sum(signs) / n
        majority_acc = max(frac_pos, 1 - frac_pos)
        print(
            f"{label}: n={n} frac_positive={frac_pos:.4f} "
            f"majority_class_baseline_accuracy={majority_acc:.4f}"
        )
        return {"n": n, "frac_positive": frac_pos, "majority_class_baseline_accuracy": majority_acc}

    print("=== Trivial-baseline control (no model) ===")
    trans_stats = report(trans_signs, "Trans")
    ind_stats = report(ind_signs, "Ind")

    # The more faithful generalization control: fix the majority class
    # using ONLY Trans pairs (as if "learned" from train-kernel data),
    # then score it on Ind -- mirrors what a model actually has to do.
    if trans_stats and ind_stats:
        trans_majority_is_positive = trans_stats["frac_positive"] >= 0.5
        ind_acc_under_trans_rule = (
            sum(1 for s in ind_signs if s == trans_majority_is_positive) / len(ind_signs)
        )
        print(
            f"Ind accuracy under Trans-derived fixed rule (predict always "
            f"'{'positive' if trans_majority_is_positive else 'negative'}'): "
            f"{ind_acc_under_trans_rule:.4f}"
        )
    return {"trans": trans_stats, "ind": ind_stats}


def magnitude_stratified_report(raw_results_paths, n_buckets=4):
    all_results = []
    for path in raw_results_paths:
        with open(path) as f:
            data = json.load(f)
        all_results.extend(data["raw_pairs"])

    if not all_results:
        print("no raw pair results loaded")
        return None

    for split in ("trans", "ind"):
        subset = [r for r in all_results if r["is_ind"] == (split == "ind")]
        if not subset:
            continue
        subset.sort(key=lambda r: abs(r["true_delta"]))
        n = len(subset)
        bucket_size = n // n_buckets
        print(f"\n=== {split.upper()} magnitude-stratified sign-match (n={n}, {n_buckets} quantile buckets by |true_delta|) ===")
        for b in range(n_buckets):
            start = b * bucket_size
            end = (b + 1) * bucket_size if b < n_buckets - 1 else n
            chunk = subset[start:end]
            sign_match_rate = sum(r["sign_match"] for r in chunk) / len(chunk)
            lo, hi = abs(chunk[0]["true_delta"]), abs(chunk[-1]["true_delta"])
            print(
                f"  bucket {b + 1}/{n_buckets} (|true_delta| in [{lo:.3f}, {hi:.3f}]): "
                f"n={len(chunk)} sign_match_rate={sign_match_rate:.4f}"
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=None, help="path to pragma_pairs_v18.json, for --trivial_baseline")
    ap.add_argument("--trivial_baseline", action="store_true")
    ap.add_argument(
        "--raw_results", nargs="+", default=None,
        help="one or more --dump_raw outputs from eval_delta_accuracy[_harp].py, for --magnitude_stratify",
    )
    ap.add_argument("--magnitude_stratify", action="store_true")
    ap.add_argument("--n_buckets", type=int, default=4)
    args = ap.parse_args()

    if args.trivial_baseline:
        if not args.pairs:
            raise SystemExit("--trivial_baseline requires --pairs")
        trivial_baseline_report(args.pairs)

    if args.magnitude_stratify:
        if not args.raw_results:
            raise SystemExit("--magnitude_stratify requires --raw_results")
        magnitude_stratified_report(args.raw_results, n_buckets=args.n_buckets)


if __name__ == "__main__":
    main()
