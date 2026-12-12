"""HARP implementation (GUIDANCE.md 2026-12-14 item 2), piece 2:
dataset assembly for HARP's architecture on our official HLSyn v18
split.

Graph structure comes from HARP's own pre-built hierarchical graphs
(repos/HARP/dse_database/generated_graphs/{poly,machsuite}/processed/
extended-pseudo-block-connected-hierarchy/*.gexf -- confirmed covers
all 37 HLSyn kernels, see notes/STATUS.md 2026-12-06). Design points
(pragma value assignments + labels) come from HLSyn's own v18 data --
GUIDANCE.md's framing is "implement HARP's architecture ... validate
on our official split," not "reproduce HARP's own numbers," so this
uses OUR labels/split throughout, HARP's graph structure only.

Node/edge one-hot features reuse features.py's existing machinery
unchanged (fit_encoders_from_graphs/base_node_features/
build_edge_index_attr) -- the hierarchy graphs use the exact same
gexf attribute convention (type/text/function/block, flow/position),
just with 1 new node type (4, pseudo_block) and 3 new edge flow values
(4/5/6) naturally absorbed into a wider fitted vocabulary.

Per the NPT mechanism (pragma_scope.py): pragma information is NOT
baked into the static per-design-point node-feature matrix at all
(unlike GNN_DSE_2L's build_node_matrix) -- it's injected at pseudo-
block nodes via the model's own NPT module, from a small per-node
pragma vector computed lazily per design point. Node/edge features are
therefore STATIC per kernel (same for every design point), and
"pseudo-block scope" (which pseudo-block nodes sit next to a pragma at
all) is also static -- only the pragma vector's *numeric values*
(tile/pipeline/parallel settings) vary per design point.
"""
import os
import sys
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

GNN_DSE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, GNN_DSE_DIR)
from features import fit_encoders_from_graphs, base_node_features, build_edge_index_attr  # noqa: E402
from dataset import (  # noqa: E402
    REGRESSION_TARGETS, IND_TEST_KERNELS, SPLIT_SEED,
    VAL_RATIO_IN_TRAIN_KERNELS, TEST_RATIO_IN_TRAIN_KERNELS, build_records_for_kernel,
)
from graphs import kernel_names, GRAPH_NAME_OVERRIDES  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pragma_scope import (  # noqa: E402
    compute_pseudo_block_nodes, find_pragma_node, fill_pragma_vector, PRAGMA_VECTOR_DIM,
    pragma_point_vector,
)

import random

DATA_ROOT = os.path.join(GNN_DSE_DIR, "..", "..", "data", "data")
HLSYN_DESIGNS_DIR = os.path.join(DATA_ROOT, "designs", "v18")

HARP_ROOT = os.path.join(GNN_DSE_DIR, "..", "..", "repos", "HARP", "dse_database", "generated_graphs")
HARP_GRAPH_DIRS = [
    os.path.join(HARP_ROOT, "poly", "processed", "extended-pseudo-block-connected-hierarchy"),
    os.path.join(HARP_ROOT, "machsuite", "processed", "extended-pseudo-block-connected-hierarchy"),
]


def load_harp_graph(kernel):
    stem = GRAPH_NAME_OVERRIDES.get(kernel, kernel)
    for d in HARP_GRAPH_DIRS:
        path = os.path.join(d, f"{stem}_processed_result.gexf")
        if os.path.exists(path):
            return nx.read_gexf(path)
    raise FileNotFoundError(f"no HARP hierarchy graph found for kernel {kernel!r}")


@dataclass
class HarpGraphAssets:
    kernel: str
    node_ids: list
    node_index: dict
    x: torch.Tensor  # static one-hot node features, (N, node_dim)
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    context_mask: torch.Tensor  # (N,) float, 1.0 for X_contextnids (P-pooling node set)
    pragma_mask: torch.Tensor  # (N,) float, 1.0 for X_pragmanids (T-pooling node set, type==3) -- GUIDANCE.md 2026-12-17 separate_T
    block_mask: torch.Tensor  # (N,) float, 1.0 for ALL pseudo-block nodes (unfiltered by pragma-adjacency) --
    # block-moe-implementation-spec.md: distinct from scope_node_idxs below, which is the pragma-adjacent
    # SUBSET used by NPT. This is HMoE's "X_pseudonids" equivalent -- the full pseudo-block node set.
    scope_node_idxs: list  # [node_index[n] for n in pseudo-block nodes with >=1 pragma neighbor]
    struct_static: np.ndarray = None  # (N, 1) decoupled-projection structural feature (II-estimate),
    # ported from dataset.py's GNN_DSE_2L_DecoupledStruct path onto HARP -- combined-approaches-run-spec.md.
    # None unless --ii_estimate is passed; normalized (z-scored, fit on train kernels only) in
    # build_harp_dataset, same convention as dataset.py's _normalize_struct_static.
    G: object = None  # kept for lazy per-design-point fill_pragma_vector calls


def build_harp_graph_assets(kernels, encoders, ii_estimate=False):
    assets = {}
    for kernel in kernels:
        G = load_harp_graph(kernel)
        node_ids, node_index, static = base_node_features(G, encoders)
        edge_index, edge_attr = build_edge_index_attr(G, node_index, encoders)

        struct_static = None
        if ii_estimate:
            # Same decoupled-projection feature as dataset.py's GNN_DSE_2L_DecoupledStruct
            # path, ported onto HARP's own hierarchy graphs (combined-approaches-run-spec.md).
            # compute_ii_estimate/compute_critical_path/find_natural_loops operate on the raw
            # networkx graph G directly, independent of which node-feature pipeline is used --
            # no HARP-specific changes needed to these functions themselves.
            from domain_features import compute_critical_path, compute_ii_estimate, find_natural_loops as _fnl

            d_loops = _fnl(G)
            cp = compute_critical_path(G, loops=d_loops)
            struct_static = compute_ii_estimate(G, loops=d_loops, critical_path=cp).reshape(-1, 1)

        context_mask = np.array(
            [1.0 if (G.nodes[n].get("type") != 3 and G.nodes[n].get("text") != "pseudo_block") else 0.0
             for n in node_ids],
            dtype=np.float32,
        )
        pragma_mask = np.array(
            [1.0 if G.nodes[n].get("type") == 3 else 0.0 for n in node_ids],
            dtype=np.float32,
        )

        all_pseudo_block_nodes = compute_pseudo_block_nodes(G)
        block_mask = np.zeros((len(node_ids),), dtype=np.float32)
        for pn in all_pseudo_block_nodes:
            block_mask[node_index[pn]] = 1.0

        scope_node_idxs = [
            node_index[pn] for pn in all_pseudo_block_nodes if find_pragma_node(G, pn)
        ]

        assets[kernel] = HarpGraphAssets(
            kernel=kernel, node_ids=node_ids, node_index=node_index,
            x=torch.from_numpy(static), edge_index=torch.from_numpy(edge_index),
            edge_attr=torch.from_numpy(edge_attr), context_mask=torch.from_numpy(context_mask),
            pragma_mask=torch.from_numpy(pragma_mask), block_mask=torch.from_numpy(block_mask),
            scope_node_idxs=scope_node_idxs, struct_static=struct_static, G=G,
        )

    if ii_estimate:
        _normalize_harp_struct_static(assets, kernels)

    return assets


def _normalize_harp_struct_static(assets, kernels):
    """z-score normalize struct_static, fit ONLY on train kernels (not in
    IND_TEST_KERNELS) so Ind-kernel statistics never leak in -- exact same
    convention as dataset.py's _normalize_struct_static, applied here to
    HARP's graph_assets dict instead."""
    train_kernels = [k for k in kernels if k not in set(IND_TEST_KERNELS)]
    train_raw = np.concatenate([assets[k].struct_static for k in train_kernels], axis=0)
    mean = train_raw.mean(axis=0)
    std = train_raw.std(axis=0) + 1e-6
    for k in assets:
        assets[k].struct_static = (assets[k].struct_static - mean) / std


class LazyHarpDataset(Dataset):
    def __init__(self, records, graph_assets):
        self.records = records
        self.graph_assets = graph_assets

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        assets = self.graph_assets[rec.kernel]
        n = assets.x.shape[0]
        pragma_vec = np.zeros((n, PRAGMA_VECTOR_DIM), dtype=np.float32)
        scope_mask = np.zeros((n,), dtype=np.float32)
        for node_idx in assets.scope_node_idxs:
            pn = assets.node_ids[node_idx]
            in_scope, vec = fill_pragma_vector(assets.G, pn, rec.point)
            if in_scope:
                scope_mask[node_idx] = 1.0
                pragma_vec[node_idx] = vec

        data = Data(x=assets.x, edge_index=assets.edge_index, edge_attr=assets.edge_attr)
        data.context_mask = assets.context_mask
        data.pragma_mask = assets.pragma_mask
        data.block_mask = assets.block_mask
        data.scope_mask = torch.from_numpy(scope_mask)
        data.pragma_vec = torch.from_numpy(pragma_vec)
        data.pragmas = torch.tensor([pragma_point_vector(rec.point)], dtype=torch.float32)
        if assets.struct_static is not None:
            data.x_struct = torch.from_numpy(assets.struct_static.astype(np.float32))
        data.y = rec.y
        if rec.raw_perf is not None:
            data.raw_perf = torch.tensor([rec.raw_perf], dtype=torch.float32)
        return data


def build_harp_dataset(task="regression", kernels=None, split_seed=SPLIT_SEED, ii_estimate=False):
    """Returns (encoders, graph_assets, splits) -- splits = {'train','val',
    'trans_test','ind_test'}, each a LazyHarpDataset. Mirrors dataset.py's
    build_dataset's train/val/trans_test/ind_test split logic exactly
    (same SPLIT_SEED/ratios/IND_TEST_KERNELS), swapping only the graph
    feature construction for HARP's hierarchy graphs.

    `ii_estimate`, if True, attaches the decoupled-projection II-estimate
    structural feature (combined-approaches-run-spec.md) -- off by
    default, so existing callers (plain HARP) are unaffected."""
    if kernels is None:
        kernels = kernel_names(HLSYN_DESIGNS_DIR)

    graphs = [load_harp_graph(k) for k in kernels]
    encoders = fit_encoders_from_graphs(graphs)
    graph_assets = build_harp_graph_assets(kernels, encoders, ii_estimate=ii_estimate)

    train_kernels = [k for k in kernels if k not in IND_TEST_KERNELS]
    test_kernels = [k for k in kernels if k in IND_TEST_KERNELS]

    train_rec, val_rec, trans_test_rec, ind_test_rec = [], [], [], []
    rng = random.Random(split_seed)
    for kernel in train_kernels:
        records = build_records_for_kernel(HLSYN_DESIGNS_DIR, kernel, task)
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
        ind_test_rec.extend(build_records_for_kernel(HLSYN_DESIGNS_DIR, kernel, task))

    splits = {
        "train": LazyHarpDataset(train_rec, graph_assets),
        "val": LazyHarpDataset(val_rec, graph_assets),
        "trans_test": LazyHarpDataset(trans_test_rec, graph_assets),
        "ind_test": LazyHarpDataset(ind_test_rec, graph_assets),
    }
    return encoders, graph_assets, splits
