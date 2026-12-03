"""Explicit structural node features (GUIDANCE.md 2026-12-06, item 4):
right now every structural signal `GNN_DSE_2L` has access to is *implicit*
(whatever its 2-layer message passing picks up from raw edges) -- this
adds 3 explicit hand-computed scalars per node, testable directly on the
from-scratch baseline, no pretraining/transplant involved at all.

Picked hand-computed scalars over a Graphormer-style structural encoding
(Laplacian eigenvector / random-walk positional encoding) deliberately:
GUIDANCE.md listed both as options and explicitly framed this item as
"much cheaper to iterate on" than pretraining -- eigenvectors have real
correctness pitfalls (sign ambiguity, numerical instability on graphs
with repeated eigenvalues) that would need careful handling to get right,
where these three are a direct, easily-checked computation reusing loop
detection this project already built and tested
(pretrain/programl_graph.py's find_natural_loops, which already works on
this exact gexf-derived networkx.DiGraph convention -- no new graph-
analysis code needed, just reuse plus 3 small per-node lookups):

  - loop_nesting_depth: how many detected natural loops (possibly
    nested) contain this node. 0 if none.
  - on_dependency_cycle: 1.0 if the node is in any detected loop body
    (i.e. on some control-flow cycle), else 0.0.
  - dist_to_loop_header: shortest control-flow distance (in edges) to
    the nearest loop header this node's loop(s) belong to, or -1.0 if
    the node isn't in any loop (kept as a literal sentinel rather than a
    large positive number, which would look like "very far" to a model
    expecting small-magnitude features).
"""
import os
import sys

import numpy as np
import networkx as nx

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "pretrain"))
from programl_graph import find_natural_loops  # noqa: E402

STRUCTURAL_FEATURE_DIM = 3


def compute_structural_features(G):
    """Returns (N, 3) float32 array, row order matching list(G.nodes())."""
    node_ids = list(G.nodes())
    node_index = {n: i for i, n in enumerate(node_ids)}
    n = len(node_ids)

    depth = np.zeros(n, dtype=np.float32)
    on_cycle = np.zeros(n, dtype=np.float32)
    dist_to_header = np.full(n, -1.0, dtype=np.float32)

    loops = find_natural_loops(G)
    control_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("flow") == 0]
    CG = nx.DiGraph()
    CG.add_nodes_from(G.nodes())
    CG.add_edges_from(control_edges)

    for header, _back_src, body, block_dist in loops:
        header_block = G.nodes[header].get("block")
        for node in body:
            i = node_index[node]
            depth[i] += 1.0
            on_cycle[i] = 1.0
            node_block = G.nodes[node].get("block")
            d = block_dist.get(node_block)
            if d is not None and (dist_to_header[i] < 0 or d < dist_to_header[i]):
                dist_to_header[i] = float(d)

    return np.stack([depth, on_cycle, dist_to_header], axis=1).astype(np.float32)
