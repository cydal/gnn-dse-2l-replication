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
"""
import json
import os
import random
from dataclasses import dataclass, field

import numpy as np
import torch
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
class DesignPointExample:
    kernel: str
    key: str
    data: Data


def build_examples_for_kernel(designs_dir, graph_cache, encoders, kernel, task):
    G, pragma_nodes = graph_cache[kernel]
    node_ids, node_index, static = base_node_features(G, encoders)
    edge_index, edge_attr = build_edge_index_attr(G, node_index, encoders)
    edge_index_t = torch.from_numpy(edge_index)
    edge_attr_t = torch.from_numpy(edge_attr)

    examples = []
    for key, point, obj in load_design_points(designs_dir, kernel):
        perf = float(obj.get("perf", 0.0))
        if task == "regression" and perf < MIN_ALLOWED_LATENCY:
            continue

        x = build_node_matrix(node_ids, node_index, static, pragma_nodes, point, encoders)
        x_t = torch.from_numpy(x)

        data = Data(x=x_t, edge_index=edge_index_t, edge_attr=edge_attr_t)
        data.kernel = kernel
        data.key = key

        if task == "regression":
            res_util = obj.get("res_util", {})
            y = [perf_to_speedup_log2(perf)] + [
                float(res_util.get(t, 0.0)) for t in REGRESSION_TARGETS[1:]
            ]
            data.y = torch.tensor([y], dtype=torch.float32)
            data.raw_perf = torch.tensor([perf], dtype=torch.float32)
        else:
            label = 1.0 if perf >= MIN_ALLOWED_LATENCY else 0.0
            data.y = torch.tensor([[label]], dtype=torch.float32)

        examples.append(DesignPointExample(kernel=kernel, key=key, data=data))
    return examples


def build_dataset(designs_dir, graphs_dir, task="regression", kernels=None):
    """Returns (encoders, splits) where splits = {'train','val','trans_test','ind_test'}
    each a list[DesignPointExample]."""
    if kernels is None:
        kernels = kernel_names(designs_dir)

    encoders, graph_cache = fit_encoders(graphs_dir, kernels)

    train_kernels = [k for k in kernels if k not in IND_TEST_KERNELS]
    test_kernels = [k for k in kernels if k in IND_TEST_KERNELS]

    train, val, trans_test, ind_test = [], [], [], []

    rng = random.Random(SPLIT_SEED)
    for kernel in train_kernels:
        examples = build_examples_for_kernel(designs_dir, graph_cache, encoders, kernel, task)
        idx = list(range(len(examples)))
        rng.shuffle(idx)
        n = len(idx)
        n_val = int(n * VAL_RATIO_IN_TRAIN_KERNELS)
        n_test = int(n * TEST_RATIO_IN_TRAIN_KERNELS)
        val_idx = idx[:n_val]
        test_idx = idx[n_val:n_val + n_test]
        train_idx = idx[n_val + n_test:]
        val.extend(examples[i] for i in val_idx)
        trans_test.extend(examples[i] for i in test_idx)
        train.extend(examples[i] for i in train_idx)

    for kernel in test_kernels:
        examples = build_examples_for_kernel(designs_dir, graph_cache, encoders, kernel, task)
        ind_test.extend(examples)

    splits = {"train": train, "val": val, "trans_test": trans_test, "ind_test": ind_test}
    return encoders, splits
