"""PyG Dataset for the Phase 1.5 JEPA/VICReg pretraining objective.

Featurization deliberately reuses HLSyn's own fitted encoders (see
notes/QUESTIONS.md, "Pretraining-corpus featurization" entry) so the
pretrained encoder's input width exactly matches fine-tuning's, allowing a
full-stack weight transplant.

No caching of computed tensors across epochs: each `__getitem__` re-parses
the small on-disk `.pb` file and rebuilds features from scratch. Slightly
more CPU per epoch, but this project has hit a real RAM-thrashing bug
before from eagerly materializing per-example tensors (see `dataset.py`'s
module docstring) -- avoiding that risk here by construction, since this
corpus (up to 20K distinct graphs, not 37-kernel near-duplicates) would
make an eager cache considerably larger than that earlier incident.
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


class PretrainData(Data):
    """Data subclass so PyG's batch collation offsets our custom
    node-index-valued attributes (mask_indices, pair_src, pair_dst) by the
    per-graph node count, same as it already does for edge_index."""

    def __inc__(self, key, value, *args, **kwargs):
        if key in ("mask_indices", "pair_src", "pair_dst"):
            return self.num_nodes
        return super().__inc__(key, value, *args, **kwargs)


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
        for attempt in range(5):
            path = self.paths[(idx + attempt) % len(self.paths)]
            with open(path, "rb") as f:
                pb_bytes = f.read()
            G = load_programl_graph(pb_bytes)
            n = G.number_of_nodes()
            if MIN_NODES <= n <= MAX_NODES:
                break
        else:
            raise RuntimeError(f"no usable graph found near index {idx}")

        node_ids, node_index, static = base_node_features(G, self.encoders)
        x = build_node_matrix(node_ids, node_index, static, [], {}, self.encoders)
        edge_index, edge_attr = build_edge_index_attr(G, node_index, self.encoders)

        loops = find_natural_loops(G)
        lc_edges = label_loop_carried_edges(G, loops)
        alias_pairs = find_memory_alias_pairs(G)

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
            x=torch.from_numpy(x),
            edge_index=torch.from_numpy(edge_index),
            edge_attr=torch.from_numpy(edge_attr),
            mask_indices=mask_indices,
            pair_src=pair_src,
            pair_dst=pair_dst,
            pair_label=pair_label,
        )
        data.num_nodes = x.shape[0]
        return data
