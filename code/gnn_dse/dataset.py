"""Assemble HLSyn SDX (v18) design points into PyG Data objects, and produce
the official 'kernels_inductive' Trans/Ind split, replicating the reference
GNN-DSE baseline (confirmed against UCLA-VAST's code, not guessed):

- Target transform (norm_method='speedup-log2', normalizer=1e7):
    y_perf = log2(normalizer / perf) / 2
    perf_pred = normalizer / 2**(2 * y_pred)          (inverse)
  util-* targets pass through unnormalized (util_normalizer=1; the raw
  res_util['util-X'] values are already 0..1 fractions).

- Point filtering: a design point is dropped if its `point` dict is empty.
  For the regression task, points with perf < MIN_ALLOWED_LATENCY (100.0)
  are also dropped (this threshold, not the json 'valid' flag, is what the
  reference code actually filters on). For the classification task, no
  points are dropped on perf, and the label is 1 if perf >= 100.0 else 0.

- Split ('kernels_inductive'): 6 kernels are held out entirely (-> Ind test
  set, no val carved from them). For each of the remaining (train) kernels,
  independently shuffle its (filtered) design points with random.Random(123)
  and take 15% -> val, 15% -> "transductive test" (== the paper's Trans
  test number), remaining 70% -> train. Train/val/transductive-test pools
  are the union across all train kernels.

Memory note: a design point's node feature matrix is >99% identical to
every other design point of the same kernel (only the handful of pragma
node rows differ). We therefore store, per kernel, ONE shared static
feature/edge tensor set (`GraphAssets`), and per design point only the
tiny `point` dict + label; the full (N, node_dim) matrix is materialized
lazily in `LazyDesignPointDataset.__getitem__`. Materializing eagerly for
all ~9-28k design points blew past this machine's 18GB of RAM (multi-GB
pickles, swapping to a crawl) -- lazy construction keeps resident memory
to a few tens of MB regardless of dataset size.
"""
import hashlib
import json
import os
import random
import sys
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

from features import (
    base_node_features, build_edge_index_attr, build_edge_index_attr_typed, build_node_matrix, fit_encoders,
    pragma_value_to_ptype_numeric, TYPED_EDGE_DIM,
)
from graphs import kernel_names

MIN_ALLOWED_LATENCY = 100.0
NORMALIZER = 1e7
REGRESSION_TARGETS = ["perf", "util-LUT", "util-FF", "util-DSP", "util-BRAM"]

IND_TEST_KERNELS = [
    "stencil-3d",
    "doitgen-red",
    "gemm-ncubed",
    "fdtd-2d",
    "jacobi-2d",
    "trmm-opt",
]
# LKO-CV: GNN_DSE_IND_KERNELS=a,b,c overrides the held-out set (default = HLSyn's). Callers that cache
# splits must key the cache on IND_OVERRIDE_TAG (see train.load_or_build_dataset).
_ind_env = os.environ.get("GNN_DSE_IND_KERNELS")
IND_OVERRIDE_TAG = ""
if _ind_env:
    IND_TEST_KERNELS = [k for k in _ind_env.split(",") if k]
    IND_OVERRIDE_TAG = "_ind" + hashlib.sha1(",".join(sorted(IND_TEST_KERNELS)).encode()).hexdigest()[:8]

SPLIT_SEED = 123
VAL_RATIO_IN_TRAIN_KERNELS = 0.15
TEST_RATIO_IN_TRAIN_KERNELS = 0.15


def perf_to_speedup_log2(perf):
    return float(np.log2(NORMALIZER / perf) / 2.0)


def speedup_log2_to_perf(y):
    return NORMALIZER / (2.0 ** (2.0 * y))


def load_design_points(designs_dir, kernel):
    with open(os.path.join(designs_dir, f"{kernel}.json")) as f:
        raw = json.load(f)
    points = []
    for key, obj in raw.items():
        point = obj.get("point", {})
        if not point:
            continue
        points.append((key, point, obj))
    return points


@dataclass
class GraphAssets:
    kernel: str
    node_ids: list
    node_index: dict
    static: np.ndarray  # (N, ntype+itype+ftype+btype)
    pragma_nodes: list  # [(node_id, varname), ...]
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    # Only populated when with_pretrain_aux=True (item 3, joint VICReg+regression
    # training -- see train.py's --joint_vicreg_weight): the raw networkx graph
    # plus structural analysis needed for mask-region/edge-pair sampling, reusing
    # pretrain/'s existing functions rather than duplicating them.
    G: object = None
    loops: list = None
    lc_edges: object = None
    alias_pairs: object = None
    # Only populated when decoupled_feature is set (GUIDANCE.md 2026-12-14
    # item 1): the raw structural scalar(s), kept SEPARATE from `static`
    # (not concatenated into the node-feature vector) so the model can
    # route it through its own decoupled projection instead -- see
    # model.GNN_DSE_2L_DecoupledStruct.
    struct_static: np.ndarray = None


@dataclass
class DesignPointRecord:
    kernel: str
    key: str
    point: dict
    y: torch.Tensor  # (1, n_targets)
    raw_perf: float = None


def build_graph_assets(
    graphs_dir, kernels, encoders, graph_cache, with_pretrain_aux=False, structural_features=False,
    typed_edges=False, critical_path_feature=False, ii_estimate_feature=False, decoupled_feature=None,
):
    assets = {}
    for kernel in kernels:
        G, pragma_nodes = graph_cache[kernel]
        node_ids, node_index, static = base_node_features(
            G, encoders, structural_features=structural_features,
            critical_path_feature=critical_path_feature, ii_estimate_feature=ii_estimate_feature,
        )
        extra = {}
        if with_pretrain_aux or typed_edges:
            sys.path.insert(0, os.path.join(os.path.dirname(__file__), "pretrain"))
            from programl_graph import find_natural_loops, label_loop_carried_edges, find_memory_alias_pairs

            loops = find_natural_loops(G)
            lc_edges = label_loop_carried_edges(G, loops)
            alias_pairs = find_memory_alias_pairs(G)
            if with_pretrain_aux:
                extra = dict(G=G, loops=loops, lc_edges=lc_edges, alias_pairs=alias_pairs)

        if typed_edges:
            edge_index, edge_attr = build_edge_index_attr_typed(G, node_index, encoders, lc_edges, alias_pairs)
        else:
            edge_index, edge_attr = build_edge_index_attr(G, node_index, encoders)

        struct_static = None
        if decoupled_feature is not None:
            from domain_features import compute_critical_path, compute_ii_estimate, find_natural_loops as _fnl

            d_loops = _fnl(G)
            if decoupled_feature == "critical_path":
                struct_static = compute_critical_path(G, loops=d_loops).reshape(-1, 1)
            elif decoupled_feature == "ii_estimate":
                cp = compute_critical_path(G, loops=d_loops)
                struct_static = compute_ii_estimate(G, loops=d_loops, critical_path=cp).reshape(-1, 1)
            else:
                raise ValueError(f"unknown decoupled_feature: {decoupled_feature!r}")

        assets[kernel] = GraphAssets(
            kernel=kernel,
            node_ids=node_ids,
            node_index=node_index,
            static=static,
            pragma_nodes=pragma_nodes,
            edge_index=torch.from_numpy(edge_index),
            edge_attr=torch.from_numpy(edge_attr),
            struct_static=struct_static,
            **extra,
        )
    # Trailing extra-feature blocks are appended in this fixed order by
    # base_node_features: [structural(3)?][critical_path(1)?][ii_estimate(1)?].
    # Each gets its OWN independent fit-on-train-only z-score normalization
    # (very different native scales/distributions), not one combined fit --
    # same pattern/reasoning as the item-4 fix below, generalized.
    offset = 0
    if structural_features:
        from structural_features import STRUCTURAL_FEATURE_DIM

        _normalize_trailing_block(assets, kernels, offset, STRUCTURAL_FEATURE_DIM)
        offset += STRUCTURAL_FEATURE_DIM
    if critical_path_feature:
        from domain_features import CRITICAL_PATH_FEATURE_DIM

        _normalize_trailing_block(assets, kernels, offset, CRITICAL_PATH_FEATURE_DIM)
        offset += CRITICAL_PATH_FEATURE_DIM
    if ii_estimate_feature:
        from domain_features import II_ESTIMATE_FEATURE_DIM

        _normalize_trailing_block(assets, kernels, offset, II_ESTIMATE_FEATURE_DIM)
        offset += II_ESTIMATE_FEATURE_DIM
    if decoupled_feature is not None:
        _normalize_struct_static(assets, kernels)
    return assets


def _normalize_struct_static(assets, kernels):
    """Same fit-on-train-only z-score normalization as _normalize_trailing_block,
    applied to the SEPARATE struct_static array (GUIDANCE.md 2026-12-14 item 1's
    decoupled-projection path) instead of a trailing column of `static`."""
    train_kernels = [k for k in kernels if k not in set(IND_TEST_KERNELS)]
    train_raw = np.concatenate([assets[k].struct_static for k in train_kernels], axis=0)
    mean = train_raw.mean(axis=0)
    std = train_raw.std(axis=0) + 1e-6
    for k in assets:
        assets[k].struct_static = (assets[k].struct_static - mean) / std


def _normalize_trailing_block(assets, kernels, offset_from_end, width):
    """Item 4 fix, notes/GUIDANCE.md 2026-12-07 item 2 (generalized
    2026-12-12 for Track B items 2-3's own extra feature columns): a
    `width`-column block starting `offset_from_end` columns before the
    end of `static` was previously appended raw, with no normalization
    -- plausible/confirmed cause of negative results for features
    appended this way. z-score normalize here, fit ONLY on train
    kernels' nodes (kernels not in IND_TEST_KERNELS) so Ind-kernel
    statistics never leak into the normalization, then apply the same
    (mean, std) to every kernel's block, train and Ind alike. Mutates
    `assets[*].static` in place; features.py/base_node_features stays
    untouched (still just appends raw values) -- normalization is
    purely a dataset-assembly-time step."""
    def _slice(static):
        n_cols = static.shape[1]
        start = n_cols - offset_from_end - width
        end = n_cols - offset_from_end
        return start, end

    train_kernels = [k for k in kernels if k not in set(IND_TEST_KERNELS)]
    train_raw = []
    for k in train_kernels:
        start, end = _slice(assets[k].static)
        train_raw.append(assets[k].static[:, start:end])
    train_raw = np.concatenate(train_raw, axis=0)
    mean = train_raw.mean(axis=0)
    std = train_raw.std(axis=0) + 1e-6
    for k in assets:
        start, end = _slice(assets[k].static)
        assets[k].static[:, start:end] = (assets[k].static[:, start:end] - mean) / std


def build_records_for_kernel(designs_dir, kernel, task):
    records = []
    for key, point, obj in load_design_points(designs_dir, kernel):
        perf = float(obj.get("perf", 0.0))
        if task == "regression" and perf < MIN_ALLOWED_LATENCY:
            continue

        if task == "regression":
            res_util = obj.get("res_util", {})
            y = [perf_to_speedup_log2(perf)] + [
                float(res_util.get(t, 0.0)) for t in REGRESSION_TARGETS[1:]
            ]
            y_t = torch.tensor([y], dtype=torch.float32)
            records.append(
                DesignPointRecord(kernel=kernel, key=key, point=point, y=y_t, raw_perf=perf)
            )
        else:
            label = 1.0 if perf >= MIN_ALLOWED_LATENCY else 0.0
            y_t = torch.tensor([[label]], dtype=torch.float32)
            records.append(DesignPointRecord(kernel=kernel, key=key, point=point, y=y_t))
    return records


class LazyDesignPointDataset(Dataset):
    """torch Dataset of DesignPointRecord that materializes a PyG Data object
    on access, sharing each kernel's static node/edge tensors."""

    def __init__(self, records, graph_assets, encoders, with_pretrain_aux=False, seed=0, numeric_normalizer=None):
        self.records = records
        self.graph_assets = graph_assets
        self.encoders = encoders
        self.with_pretrain_aux = with_pretrain_aux
        self.numeric_normalizer = numeric_normalizer
        self.rng = random.Random(seed) if with_pretrain_aux else None

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        assets = self.graph_assets[rec.kernel]
        x = build_node_matrix(
            assets.node_ids, assets.node_index, assets.static, assets.pragma_nodes,
            rec.point, self.encoders, numeric_normalizer=self.numeric_normalizer,
        )
        if self.with_pretrain_aux:
            sys.path.insert(0, os.path.join(os.path.dirname(__file__), "pretrain"))
            from mask_and_pairs import choose_mask_region, sample_edge_pairs
            from pretrain_dataset import PretrainData

            region = choose_mask_region(assets.G, assets.loops, self.rng)
            mask_indices = torch.tensor([assets.node_index[n] for n in region], dtype=torch.long)
            pairs = sample_edge_pairs(assets.G, assets.loops, assets.lc_edges, assets.alias_pairs, self.rng)
            if pairs:
                pair_src = torch.tensor([assets.node_index[a] for a, b, l in pairs], dtype=torch.long)
                pair_dst = torch.tensor([assets.node_index[b] for a, b, l in pairs], dtype=torch.long)
                pair_label = torch.tensor([l for a, b, l in pairs], dtype=torch.long)
            else:
                pair_src = torch.zeros(0, dtype=torch.long)
                pair_dst = torch.zeros(0, dtype=torch.long)
                pair_label = torch.zeros(0, dtype=torch.long)
            data = PretrainData(
                x=torch.from_numpy(x),
                edge_index=assets.edge_index,
                edge_attr=assets.edge_attr,
                mask_indices=mask_indices,
                pair_src=pair_src,
                pair_dst=pair_dst,
                pair_label=pair_label,
            )
            data.num_nodes = x.shape[0]
        else:
            data = Data(
                x=torch.from_numpy(x),
                edge_index=assets.edge_index,
                edge_attr=assets.edge_attr,
            )
        data.y = rec.y
        if rec.raw_perf is not None:
            data.raw_perf = torch.tensor([rec.raw_perf], dtype=torch.float32)
        if assets.struct_static is not None:
            data.x_struct = torch.from_numpy(assets.struct_static.astype(np.float32))
        return data


def fit_numeric_normalizer(records, graph_assets):
    """Phase 1.5 (GUIDANCE.md 2026-12-11, variant 2): fit (mean, std) of
    the raw numeric pragma-value slot over `records` (meant to be called
    with TRAIN records only -- fit-on-train/apply-to-all, same pattern
    already used for structural_features.py's normalization fix).
    Recomputes each record's numeric values directly (reusing
    pragma_value_to_ptype_numeric) rather than threading through
    build_node_matrix, since this is a one-time pre-pass over train
    points only, not a per-epoch cost."""
    values = []
    for rec in records:
        assets = graph_assets[rec.kernel]
        for _, varname, reduction in assets.pragma_nodes:
            _, numeric = pragma_value_to_ptype_numeric(rec.point.get(varname), reduction)
            values.append(numeric)
    values = np.array(values, dtype=np.float32)
    mean = float(values.mean())
    std = float(values.std()) + 1e-6
    return mean, std


def build_dataset(
    designs_dir, graphs_dir, task="regression", kernels=None, split_seed=SPLIT_SEED,
    encoders=None, with_pretrain_aux=False, structural_features=False, numeric_normalize=False,
    typed_edges=False, critical_path_feature=False, ii_estimate_feature=False, decoupled_feature=None,
):
    """Returns (encoders, graph_assets, splits) where splits = {'train','val',
    'trans_test','ind_test'}, each a LazyDesignPointDataset.

    `encoders`, if given, overrides fitting a fresh vocabulary on this
    dataset's own graphs -- used to re-featurize HLSyn through a
    pretraining-corpus-fit vocabulary for a full-encoder-stack transplant
    (see train.py's --encoders_from). Default (None) is Phase 1's
    original, unchanged behavior: fit fresh on these graphs.

    `with_pretrain_aux`, if True, additionally attaches mask-region/typed-
    edge-pair fields to every returned Data object (see train.py's
    --joint_vicreg_weight, item 3 in notes/GUIDANCE.md 2026-12-05) -- off
    by default, so existing callers are completely unaffected.

    `structural_features`, if True, appends 3 explicit structural scalars
    to every node's feature vector (see structural_features.py, item 4 in
    notes/GUIDANCE.md 2026-12-06) -- also off by default; the caller is
    responsible for sizing the model's `in_dim` as
    `encoders.node_dim + 3` when this is on, since `encoders.node_dim`
    itself only ever reflects the one-hot category counts."""
    if kernels is None:
        kernels = kernel_names(designs_dir)

    fitted_encoders, graph_cache = fit_encoders(graphs_dir, kernels)
    encoders = encoders or fitted_encoders
    graph_assets = build_graph_assets(
        graphs_dir, kernels, encoders, graph_cache,
        with_pretrain_aux=with_pretrain_aux, structural_features=structural_features, typed_edges=typed_edges,
        critical_path_feature=critical_path_feature, ii_estimate_feature=ii_estimate_feature,
        decoupled_feature=decoupled_feature,
    )

    train_kernels = [k for k in kernels if k not in IND_TEST_KERNELS]
    test_kernels = [k for k in kernels if k in IND_TEST_KERNELS]

    train_rec, val_rec, trans_test_rec, ind_test_rec = [], [], [], []

    rng = random.Random(split_seed)
    for kernel in train_kernels:
        records = build_records_for_kernel(designs_dir, kernel, task)
        idx = list(range(len(records)))
        rng.shuffle(idx)
        n = len(idx)
        n_val = int(n * VAL_RATIO_IN_TRAIN_KERNELS)
        n_test = int(n * TEST_RATIO_IN_TRAIN_KERNELS)
        val_idx = idx[:n_val]
        test_idx = idx[n_val:n_val + n_test]
        train_idx = idx[n_val + n_test:]
        val_rec.extend(records[i] for i in val_idx)
        trans_test_rec.extend(records[i] for i in test_idx)
        train_rec.extend(records[i] for i in train_idx)

    for kernel in test_kernels:
        records = build_records_for_kernel(designs_dir, kernel, task)
        ind_test_rec.extend(records)

    numeric_normalizer = fit_numeric_normalizer(train_rec, graph_assets) if numeric_normalize else None
    if numeric_normalizer is not None:
        print(f"fit numeric pragma-value normalizer on train split: mean={numeric_normalizer[0]:.4f} std={numeric_normalizer[1]:.4f}")

    splits = {
        "train": LazyDesignPointDataset(train_rec, graph_assets, encoders, with_pretrain_aux=with_pretrain_aux, seed=split_seed, numeric_normalizer=numeric_normalizer),
        "val": LazyDesignPointDataset(val_rec, graph_assets, encoders, with_pretrain_aux=with_pretrain_aux, seed=split_seed, numeric_normalizer=numeric_normalizer),
        "trans_test": LazyDesignPointDataset(trans_test_rec, graph_assets, encoders, with_pretrain_aux=with_pretrain_aux, seed=split_seed, numeric_normalizer=numeric_normalizer),
        "ind_test": LazyDesignPointDataset(ind_test_rec, graph_assets, encoders, with_pretrain_aux=with_pretrain_aux, seed=split_seed, numeric_normalizer=numeric_normalizer),
    }
    return encoders, graph_assets, splits
