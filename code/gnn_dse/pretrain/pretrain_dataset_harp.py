"""PyG Dataset for pretraining on HARP's pragma-containing kernels
(GUIDANCE.md 2026-12-05, item 2) -- converted to HLSyn's own JSON/gexf
convention by convert_harp_to_json.py, so this reuses graphs.py/
features.py/dataset.py's HLSyn loaders completely unchanged, unlike the
ProGraML corpus (which needed programl_graph.py's protobuf conversion).

Each design point of each kernel gets REAL pragma values via
build_node_matrix (unlike the ProGraML-corpus pretraining, where the
ptype/numeric slots were always zero -- this run specifically tests
whether that was a meaningful part of what hurt v1/v2). Per-kernel
structural analysis (loops, loop-carried-dependency edges, memory-alias
pairs) is computed once per kernel and shared across all of that
kernel's design points, since pragma *values* don't change graph
*topology* -- only 31 kernels, so caching all of them in memory is
trivially small (nowhere near the earlier near-miss from caching
per-design-point tensors for ~9-28K points of only 37 underlying
graphs).
"""
import os
import random
import sys

import torch
from torch.utils.data import Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from features import base_node_features, build_edge_index_attr, build_node_matrix, fit_encoders  # noqa: E402
from graphs import kernel_names, load_kernel_graph  # noqa: E402
from dataset import load_design_points  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from programl_graph import find_natural_loops, label_loop_carried_edges, find_memory_alias_pairs  # noqa: E402
from mask_and_pairs import choose_mask_region, sample_edge_pairs  # noqa: E402
from pretrain_dataset import PretrainData  # noqa: E402


def fit_harp_encoders(designs_dir, graphs_dir):
    kernels = kernel_names(designs_dir)
    return fit_encoders(graphs_dir, kernels)


class HarpPretrainDataset(Dataset):
    def __init__(self, designs_dir, graphs_dir, encoders, seed=0):
        self.encoders = encoders
        self.rng = random.Random(seed)
        self.kernel_cache = {}
        self.records = []  # (kernel, point dict)

        for kernel in kernel_names(designs_dir):
            G, pragma_nodes = load_kernel_graph(graphs_dir, kernel)
            node_ids, node_index, static = base_node_features(G, encoders)
            edge_index, edge_attr = build_edge_index_attr(G, node_index, encoders)
            loops = find_natural_loops(G)
            lc_edges = label_loop_carried_edges(G, loops)
            alias_pairs = find_memory_alias_pairs(G)
            self.kernel_cache[kernel] = {
                "G": G,
                "pragma_nodes": pragma_nodes,
                "node_ids": node_ids,
                "node_index": node_index,
                "static": static,
                "edge_index": torch.from_numpy(edge_index),
                "edge_attr": torch.from_numpy(edge_attr),
                "loops": loops,
                "lc_edges": lc_edges,
                "alias_pairs": alias_pairs,
            }
            for _key, point, _obj in load_design_points(designs_dir, kernel):
                self.records.append((kernel, point))

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        kernel, point = self.records[idx]
        c = self.kernel_cache[kernel]
        x = build_node_matrix(c["node_ids"], c["node_index"], c["static"], c["pragma_nodes"], point, self.encoders)

        region = choose_mask_region(c["G"], c["loops"], self.rng)
        mask_indices = torch.tensor([c["node_index"][n] for n in region], dtype=torch.long)

        pairs = sample_edge_pairs(c["G"], c["loops"], c["lc_edges"], c["alias_pairs"], self.rng)
        if pairs:
            pair_src = torch.tensor([c["node_index"][a] for a, b, l in pairs], dtype=torch.long)
            pair_dst = torch.tensor([c["node_index"][b] for a, b, l in pairs], dtype=torch.long)
            pair_label = torch.tensor([l for a, b, l in pairs], dtype=torch.long)
        else:
            pair_src = torch.zeros(0, dtype=torch.long)
            pair_dst = torch.zeros(0, dtype=torch.long)
            pair_label = torch.zeros(0, dtype=torch.long)

        data = PretrainData(
            x=torch.from_numpy(x),
            edge_index=c["edge_index"],
            edge_attr=c["edge_attr"],
            mask_indices=mask_indices,
            pair_src=pair_src,
            pair_dst=pair_dst,
            pair_label=pair_label,
        )
        data.num_nodes = x.shape[0]
        return data
