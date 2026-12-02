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
import json
import os
import random
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

from features import base_node_features, build_edge_index_attr, build_node_matrix, fit_encoders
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


@dataclass
class DesignPointRecord:
    kernel: str
    key: str
    point: dict
    y: torch.Tensor  # (1, n_targets)
    raw_perf: float = None


def build_graph_assets(graphs_dir, kernels, encoders, graph_cache):
    assets = {}
    for kernel in kernels:
        G, pragma_nodes = graph_cache[kernel]
        node_ids, node_index, static = base_node_features(G, encoders)
        edge_index, edge_attr = build_edge_index_attr(G, node_index, encoders)
        assets[kernel] = GraphAssets(
            kernel=kernel,
            node_ids=node_ids,
            node_index=node_index,
            static=static,
            pragma_nodes=pragma_nodes,
            edge_index=torch.from_numpy(edge_index),
            edge_attr=torch.from_numpy(edge_attr),
        )
    return assets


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

    def __init__(self, records, graph_assets, encoders):
        self.records = records
        self.graph_assets = graph_assets
        self.encoders = encoders

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        assets = self.graph_assets[rec.kernel]
        x = build_node_matrix(
            assets.node_ids, assets.node_index, assets.static, assets.pragma_nodes,
            rec.point, self.encoders,
        )
        data = Data(
            x=torch.from_numpy(x),
            edge_index=assets.edge_index,
            edge_attr=assets.edge_attr,
        )
        data.y = rec.y
        if rec.raw_perf is not None:
            data.raw_perf = torch.tensor([rec.raw_perf], dtype=torch.float32)
        return data


def build_dataset(designs_dir, graphs_dir, task="regression", kernels=None, split_seed=SPLIT_SEED, encoders=None):
    """Returns (encoders, graph_assets, splits) where splits = {'train','val',
    'trans_test','ind_test'}, each a LazyDesignPointDataset.

    `encoders`, if given, overrides fitting a fresh vocabulary on this
    dataset's own graphs -- used to re-featurize HLSyn through a
    pretraining-corpus-fit vocabulary for a full-encoder-stack transplant
    (see train.py's --encoders_from). Default (None) is Phase 1's
    original, unchanged behavior: fit fresh on these graphs."""
    if kernels is None:
        kernels = kernel_names(designs_dir)

    fitted_encoders, graph_cache = fit_encoders(graphs_dir, kernels)
    encoders = encoders or fitted_encoders
    graph_assets = build_graph_assets(graphs_dir, kernels, encoders, graph_cache)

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

    splits = {
        "train": LazyDesignPointDataset(train_rec, graph_assets, encoders),
        "val": LazyDesignPointDataset(val_rec, graph_assets, encoders),
        "trans_test": LazyDesignPointDataset(trans_test_rec, graph_assets, encoders),
        "ind_test": LazyDesignPointDataset(ind_test_rec, graph_assets, encoders),
    }
    return encoders, graph_assets, splits
