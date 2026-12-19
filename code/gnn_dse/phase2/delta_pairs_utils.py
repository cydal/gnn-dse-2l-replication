"""Shared helper for the delta-consistency training objective
(delta-consistency-training-spec.md): load mined single-pragma-edit pairs,
restricted to Trans kernels (Ind kernels must never appear in training --
they're the generalization test) AND restricted to pairs whose BOTH
endpoints are literally in the train split (not val/trans_test), so
training on them can't leak information into either evaluation split.

Pure stdlib except for the point_key convention, which must match
eval_delta_accuracy.py's exactly (json.dumps(point, sort_keys=True)) so a
pair's endpoint dict matches the record it was mined from.
"""
import json

IND_TEST_KERNELS = {
    "stencil-3d", "doitgen-red", "gemm-ncubed", "fdtd-2d", "jacobi-2d", "trmm-opt",
}
import os as _os
if _os.environ.get("GNN_DSE_IND_KERNELS"):  # LKO-CV override, same convention as dataset.py
    IND_TEST_KERNELS = {k for k in _os.environ["GNN_DSE_IND_KERNELS"].split(",") if k}


def point_key(point):
    return json.dumps(point, sort_keys=True)


def load_train_only_delta_pairs(pairs_path, train_records):
    """train_records: the records list backing the train split (e.g.
    splits['train'].records) -- used both to restrict pairs to the train
    set and to build the kernel -> {point_key: index} lookup needed to
    fetch each endpoint's Data object via the train dataset's own
    __getitem__ (so training reuses the exact same featurization path,
    not a second implementation).

    Returns (pairs, index_by_kernel) where pairs is a list of
    {kernel, from_idx, to_idx, true_delta} (indices into train_records)
    and index_by_kernel[kernel] is the point_key -> train_records-index
    map (handy for debugging / reuse)."""
    index_by_kernel = {}
    for i, rec in enumerate(train_records):
        index_by_kernel.setdefault(rec.kernel, {})[point_key(rec.point)] = i

    with open(pairs_path) as f:
        all_pairs = json.load(f)

    pairs = []
    for kernel, kernel_data in all_pairs.items():
        if kernel in IND_TEST_KERNELS:
            continue
        by_key = index_by_kernel.get(kernel)
        if not by_key:
            continue
        for pair in kernel_data["pairs"]:
            true_delta = pair.get("delta_perf_log2")
            if true_delta is None:
                continue
            from_idx = by_key.get(point_key(pair["from_point"]))
            to_idx = by_key.get(point_key(pair["to_point"]))
            if from_idx is None or to_idx is None:
                continue  # one or both endpoints landed in val/trans_test, not train -- skip to avoid leakage
            pairs.append({"kernel": kernel, "from_idx": from_idx, "to_idx": to_idx, "true_delta": true_delta})
    return pairs, index_by_kernel
