"""Phase 1.5, Track B items 2-3 (GUIDANCE.md 2026-12-12): real
structural/mechanistic domain quantities, computed directly from the
gexf graph (no new training-time dependency on source-text parsing).

**Scope correction, stated explicitly rather than silently dropped**:
item 2's full spec asked for three sub-components -- (a) loop trip
counts/bounds, (b) array dimensionality/partition-factor interactions,
and (c) critical-path length weighted by per-operation-type latency.
Only (c) is implemented here. (a) and (b) would require reliably
mapping parsed C-source loop bounds / array declarations back onto
specific graph nodes -- HLSyn's gexf graphs don't carry a direct
source-line-to-node mapping we can rely on, and a fragile regex-based
alignment risks silently mislabeling nodes (e.g. attributing the wrong
loop's trip count to a node) in a way that would be hard to catch
later. Rather than ship that risk, (a)/(b) are left unimplemented this
round -- flagging this as a real, acknowledged gap, not overclaiming
"real structural domain quantities" fully covers the spec.

**Item 2 (c): weighted critical-path length.** Longest-path-length (in
estimated latency *cycles*, not edge hops -- directly addresses
GUIDANCE.md's "not unweighted hop count" instruction, replacing item 4's
coarse topological depth/cycle features with something latency-aware)
from any DAG entry to each node, computed via a DP over a topological
order of the graph's control+data edges with loop *back*-edges excluded
(identified via pretrain/programl_graph.py's find_natural_loops, reused
as-is -- excluding back-edges turns the loop-containing CFG into a DAG
suitable for a single topological-order longest-path computation,
matching how this project's other structural analyses already handle
loops). Per-opcode latency table below is a rough, documented HLS-
typical estimate (cycles), not derived from any real HLS tool's timing
report -- say so rather than imply precision we don't have.

**Item 3: II-estimate / recurrence-distance.** Depends on item 1's
loop-carried-dependency edge detection (label_loop_carried_edges,
reused directly, not reimplemented) plus item 2's weighted critical
path: for each loop-carried edge (a -> b) within a loop body, the
recurrence distance around that specific carried dependency is
estimated as `critical_path[a] + latency(a) - critical_path[b]` (the
estimated cycles needed to produce `a`'s value measured from the same
reference point `b` was computed from) -- a simple, standard
HLS-literature definition of recurrence distance (which lower-bounds a
loop's achievable Initiation Interval), not a novel formula. Each
loop's node set gets the MAX such distance over all its own
loop-carried edges (0 if the loop has none)."""
import sys
import os

import numpy as np
import networkx as nx

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "pretrain"))
from programl_graph import find_natural_loops, label_loop_carried_edges  # noqa: E402

CRITICAL_PATH_FEATURE_DIM = 1
II_ESTIMATE_FEATURE_DIM = 1

# Rough, documented HLS-typical per-opcode latency estimates in cycles --
# NOT derived from any real HLS tool's timing report. Instruction-node
# `text` values are ProGraML/LLVM-style opcodes (confirmed by direct
# inspection elsewhere in this project, e.g. graphs.py's docstring).
OPCODE_LATENCY = {
    "load": 2, "store": 2,
    "fadd": 3, "fsub": 3, "fmul": 5, "fdiv": 12, "fcmp": 2,
    "add": 1, "sub": 1, "mul": 3, "sdiv": 10, "udiv": 10, "icmp": 1,
    "call": 6, "br": 0, "phi": 0, "ret": 0,
    "getelementptr": 0, "sext": 0, "zext": 0, "trunc": 0, "bitcast": 0, "alloca": 0,
}
DEFAULT_INSTRUCTION_LATENCY = 1  # unlisted opcode fallback
NON_INSTRUCTION_LATENCY = 0  # variable/constant nodes (type != 0): pass-through, no compute time


def _node_latency(G, node):
    attrs = G.nodes[node]
    if attrs.get("type") != 0:  # not an instruction node
        return NON_INSTRUCTION_LATENCY
    return OPCODE_LATENCY.get(attrs.get("text"), DEFAULT_INSTRUCTION_LATENCY)


def _acyclic_edges(G, loops):
    back_edges = {(back_src, header) for header, back_src, _body, _dist in loops}
    return [
        (u, v) for u, v, d in G.edges(data=True)
        if d.get("flow") in (0, 1) and (u, v) not in back_edges
    ]


def compute_critical_path(G, loops=None):
    """Returns (N,) float32 array, row order matching list(G.nodes())."""
    if loops is None:
        loops = find_natural_loops(G)
    node_ids = list(G.nodes())
    node_index = {n: i for i, n in enumerate(node_ids)}
    n = len(node_ids)

    DAG = nx.DiGraph()
    DAG.add_nodes_from(node_ids)
    DAG.add_edges_from(_acyclic_edges(G, loops))

    dist = {node: 0.0 for node in node_ids}
    for node in nx.topological_sort(DAG):
        lat = _node_latency(G, node)
        for succ in DAG.successors(node):
            candidate = dist[node] + lat
            if candidate > dist[succ]:
                dist[succ] = candidate

    out = np.zeros(n, dtype=np.float32)
    for node, d in dist.items():
        out[node_index[node]] = d
    return out


def compute_ii_estimate(G, loops=None, critical_path=None):
    """Returns (N,) float32 array, row order matching list(G.nodes())."""
    if loops is None:
        loops = find_natural_loops(G)
    node_ids = list(G.nodes())
    node_index = {n: i for i, n in enumerate(node_ids)}
    n = len(node_ids)

    if critical_path is None:
        critical_path = compute_critical_path(G, loops=loops)

    out = np.zeros(n, dtype=np.float32)
    for header, back_src, body, _block_dist in loops:
        lc_edges = label_loop_carried_edges(G, [(header, back_src, body, _block_dist)])
        if not lc_edges:
            continue
        max_recur = 0.0
        for a, b in lc_edges:
            ia, ib = node_index[a], node_index[b]
            lat_a = _node_latency(G, a)
            recur = critical_path[ia] + lat_a - critical_path[ib]
            if recur > max_recur:
                max_recur = recur
        for node in body:
            out[node_index[node]] = max(out[node_index[node]], max_recur)
    return out
