"""PyG Dataset for the Phase 1.5 JEPA/VICReg pretraining objective.

Featurization deliberately reuses HLSyn's own fitted encoders (see
notes/QUESTIONS.md, "Pretraining-corpus featurization" entry) so the
pretrained encoder's input width exactly matches fine-tuning's, allowing a
full-stack weight transplant.

**On-disk feature cache** (`<name>.ProgramGraph.pb.featcache.pt`, written
next to each sampled `.pb`): protobuf-parsing + per-node one-hot encoding
+ loop/memory-alias detection are all deterministic given a graph and the
(fixed) HLSyn encoders, so recomputing them on every single epoch was pure
waste -- confirmed as the actual bottleneck (GPU sitting near 0% util
while 4 CPU workers sat pinned at 100%, see notes/STATUS.md). Caching this
is safe memory-wise unlike the earlier RAM-thrashing bug this project hit
(see `dataset.py`'s module docstring): that bug was ~28K *design points*
eagerly duplicating the same ~37 underlying graphs in RAM; here every one
of the ~10K graphs is genuinely distinct, so a cache is proportional to
real data size, not duplicated, and it lives on disk, not resident RAM --
estimated ~5-6GB for 10K graphs, trivial against this box's 69GB free
disk. Only the parts that are deterministic per-graph are cached (node/edge
tensors, the networkx graph itself, loop/alias structural info); mask
region and edge-pair sampling stay randomized per access, as intended for
augmentation diversity across epochs.
"""
import glob
import os
import random
import sys

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from features import base_node_features, build_edge_index_attr  # noqa: E402
from dataset import build_node_matrix  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from programl_graph import (  # noqa: E402
    load_programl_graph,
    find_natural_loops,
    label_loop_carried_edges,
    find_memory_alias_pairs,
)
from mask_and_pairs import choose_mask_region, sample_edge_pairs  # noqa: E402

MAX_NODES = 4000  # skip pathologically large graphs (keeps batches/VRAM predictable on a single T4)
MIN_NODES = 6  # need enough nodes for a meaningful mask region
CACHE_SUFFIX = ".featcache.pt"


class PretrainData(Data):
    """Data subclass so PyG's batch collation offsets our custom
    node-index-valued attributes (mask_indices, pair_src, pair_dst) by the
    per-graph node count, same as it already does for edge_index."""

    def __inc__(self, key, value, *args, **kwargs):
        if key in ("mask_indices", "pair_src", "pair_dst"):
            return self.num_nodes
        return super().__inc__(key, value, *args, **kwargs)


def compute_graph_assets(path, encoders):
    """The deterministic, expensive-once part: parse the .pb, featurize,
    detect loops/memory-alias. Returns a plain dict (picklable, used both
    as the disk-cache payload and the in-memory return value).

    Checks node count against MIN/MAX_NODES *immediately after parsing*
    (parsing itself is cheap and linear; it's the per-node one-hot loop in
    `base_node_features` and the O(mem_nodes^2) memory-alias search below
    that blow up) and returns a lightweight `{"skip": True}` payload
    without doing any of that work for oversized graphs. This matters in
    practice: the sampled corpus includes a few dozen multi-megabyte files
    (up to 29MB, tens of thousands of nodes -- large Linux-kernel/
    TensorFlow compilation units) that would otherwise each take minutes
    and stall a whole worker process. The skip decision is cached too, so
    it's only paid once per oversized graph, not once per epoch."""
    with open(path, "rb") as f:
        pb_bytes = f.read()
    G = load_programl_graph(pb_bytes)
    n = G.number_of_nodes()
    if not (MIN_NODES <= n <= MAX_NODES):
        return {"skip": True, "num_nodes": n, "node_dim": encoders.node_dim, "edge_dim": encoders.edge_dim}

    node_ids, node_index, static = base_node_features(G, encoders)
    x = build_node_matrix(node_ids, node_index, static, [], {}, encoders)
    edge_index, edge_attr = build_edge_index_attr(G, node_index, encoders)

    loops = find_natural_loops(G)
    lc_edges = label_loop_carried_edges(G, loops)
    alias_pairs = find_memory_alias_pairs(G)

    # x/edge_attr are one-hot (a handful of 1s per row out of node_dim/edge_dim
    # columns) -- dense storage is fine at HLSyn's native widths (158/7) but
    # became ~25KB/node once the vocab was refit on the full pretraining
    # corpus (node_dim=6521: see notes/STATUS.md). Store sparse on disk
    # (~500x smaller for this density) and densify on load in __getitem__;
    # this is purely a cache-serialization format, not a modeling change.
    return {
        "G": G,
        "node_index": node_index,
        "x": torch.from_numpy(x).to_sparse(),
        "edge_index": torch.from_numpy(edge_index),
        "edge_attr": torch.from_numpy(edge_attr).to_sparse(),
        "loops": loops,
        "lc_edges": lc_edges,
        "alias_pairs": alias_pairs,
        "node_dim": encoders.node_dim,
        "edge_dim": encoders.edge_dim,
    }


def load_or_compute_graph_assets(path, encoders, force_recompute=False):
    cache_path = path + CACHE_SUFFIX
    if not force_recompute and os.path.exists(cache_path):
        try:
            payload = torch.load(cache_path, weights_only=False)
            if payload.get("node_dim") == encoders.node_dim and payload.get("edge_dim") == encoders.edge_dim:
                return payload
        except Exception:
            pass  # fall through and recompute a fresh cache file
    payload = compute_graph_assets(path, encoders)
    torch.save(payload, cache_path)
    return payload


class ProgramlPretrainDataset(Dataset):
    def __init__(self, pb_dir, encoders, manifest_name="manifest.txt", seed=0):
        manifest_path = os.path.join(pb_dir, manifest_name)
        if os.path.exists(manifest_path):
            with open(manifest_path) as f:
                names = [line.strip() for line in f if line.strip()]
            self.paths = [os.path.join(pb_dir, n) for n in names]
        else:
            self.paths = sorted(glob.glob(os.path.join(pb_dir, "*.pb")))
        self.encoders = encoders
        self.seed = seed
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        for attempt in range(10):
            path = self.paths[(idx + attempt) % len(self.paths)]
            assets = load_or_compute_graph_assets(path, self.encoders)
            if not assets.get("skip"):
                break
        else:
            raise RuntimeError(f"no usable graph found near index {idx}")

        G = assets["G"]
        node_index = assets["node_index"]
        loops, lc_edges, alias_pairs = assets["loops"], assets["lc_edges"], assets["alias_pairs"]

        region = choose_mask_region(G, loops, self.rng)
        mask_indices = torch.tensor([node_index[n] for n in region], dtype=torch.long)

        pairs = sample_edge_pairs(G, loops, lc_edges, alias_pairs, self.rng)
        if pairs:
            pair_src = torch.tensor([node_index[a] for a, b, l in pairs], dtype=torch.long)
            pair_dst = torch.tensor([node_index[b] for a, b, l in pairs], dtype=torch.long)
            pair_label = torch.tensor([l for a, b, l in pairs], dtype=torch.long)
        else:
            pair_src = torch.zeros(0, dtype=torch.long)
            pair_dst = torch.zeros(0, dtype=torch.long)
            pair_label = torch.zeros(0, dtype=torch.long)

        data = PretrainData(
            x=assets["x"].to_dense(),
            edge_index=assets["edge_index"],
            edge_attr=assets["edge_attr"].to_dense(),
            mask_indices=mask_indices,
            pair_src=pair_src,
            pair_dst=pair_dst,
            pair_label=pair_label,
        )
        data.num_nodes = assets["x"].shape[0]
        return data
