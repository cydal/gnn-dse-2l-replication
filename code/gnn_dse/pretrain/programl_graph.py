"""Convert a ProGraML `ProgramGraph` protobuf into the same
networkx.DiGraph attribute convention `graphs.py`/`features.py` expect
(node `type`/`text`/`function`/`block`, edge `flow`/`position` -- see
`graphs.py`'s module docstring), plus heuristics for the two edge
categories the Phase 1.5 pretraining objective needs beyond ProGraML's
native `flow` enum: loop-carried-dependency and memory-alias.

ProGraML's native Node.type (INSTRUCTION=0, VARIABLE=1, CONSTANT=2, TYPE=3)
and Edge.flow (CONTROL=0, DATA=1, CALL=2, TYPE=3) enums line up numerically
with GNN-DSE's gexf convention for values 0-2; value 3 means something
different (ProGraML's generic "TYPE" vs. GNN-DSE's HLS-specific "pragma")
but is harmless to leave as-is -- see notes/QUESTIONS.md,
"Pretraining-corpus featurization" entry, for why this is an accepted
tradeoff rather than a bug.

Loop and memory-alias detection here are documented engineering heuristics
(the brief explicitly calls for "your engineering judgment," not a
specific algorithm) -- not a full dominator-tree/alias analysis:

- **Natural loops**: back-edges found via iterative DFS over CONTROL-flow
  edges only (classic white/gray/black cycle detection, iterative to avoid
  Python recursion limits on large CFGs). For a back-edge `u -> v` (so `v`
  dominates-ish `u` in DFS terms, treated as the loop header), the loop
  body is approximated as (forward-reachable-from-`v`) INTERSECT
  (nodes-that-can-reach-`u`) -- i.e. nodes on some path from header to
  back-edge source, inclusive.
- **Loop-carried-dependency edges**: a DATA edge `(a, b)` where both `a`
  and `b` are in the same detected loop body (resolved via their `block`
  attribute, since VARIABLE/CONSTANT nodes carry no CONTROL edges of
  their own) AND `a`'s block is strictly farther from the loop header
  (BFS distance over the loop's CONTROL-flow body, a cheap proxy for
  "later in the loop body") than `b`'s -- i.e. the data dependency runs
  backward relative to forward execution order within the loop, the
  structural signature of "this value was defined in a previous
  iteration."
- **Memory-alias node pairs**: among INSTRUCTION nodes whose `text` is a
  memory op (`load`, `store`, `getelementptr`), two are called alias-
  related if their DATA-edge predecessor sets (BFS up to depth 2, stopping
  at `alloca`/`getelementptr`/VARIABLE-type nodes as likely pointer
  origins) intersect -- i.e. they trace back to a shared pointer-ish
  origin within a short hop count. Approximate, not real alias analysis.
"""
import collections
import os
import random
import sys

import networkx as nx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "programl_proto"))
from programl.proto import program_graph_pb2  # noqa: E402

MEM_OPS = {"load", "store", "getelementptr"}
POINTER_ORIGIN_OPS = {"alloca", "getelementptr"}


def load_programl_graph(pb_bytes):
    """-> networkx.DiGraph with node attrs type/text/function/block and
    edge attrs flow/position, matching graphs.py's gexf convention."""
    g = program_graph_pb2.ProgramGraph()
    g.ParseFromString(pb_bytes)
    G = nx.DiGraph()
    for i, n in enumerate(g.node):
        G.add_node(i, type=int(n.type), text=n.text, function=int(n.function), block=int(n.block))
    for e in g.edge:
        if e.source == e.target:
            continue
        G.add_edge(int(e.source), int(e.target), flow=int(e.flow), position=int(e.position))
    return G


def _iterative_back_edges(CG):
    """Back-edges (u, v) in directed graph CG via iterative white/gray/black DFS."""
    WHITE, GRAY, BLACK = 0, 1, 2
    color = {n: WHITE for n in CG.nodes()}
    back_edges = []
    for start in CG.nodes():
        if color[start] != WHITE:
            continue
        stack = [(start, iter(CG.successors(start)))]
        color[start] = GRAY
        while stack:
            node, it = stack[-1]
            advanced = False
            for nxt in it:
                if color[nxt] == WHITE:
                    color[nxt] = GRAY
                    stack.append((nxt, iter(CG.successors(nxt))))
                    advanced = True
                    break
                elif color[nxt] == GRAY:
                    back_edges.append((node, nxt))
            if not advanced:
                color[node] = BLACK
                stack.pop()
    return back_edges


def find_natural_loops(G):
    """Returns list of (header, back_edge_src, body_node_set, block_dist)
    where body_node_set is the CONTROL-flow-connected (i.e. INSTRUCTION-only)
    loop body, and block_dist maps block-id -> BFS distance from the
    header's block. VARIABLE/CONSTANT nodes have no CONTROL edges of their
    own (ProGraML routes data dependencies through them instead, e.g.
    INSTRUCTION -[DATA]-> VARIABLE -[DATA]-> INSTRUCTION), so loop
    membership/ordering for *them* is resolved via their `block` attribute
    against this block_dist map, not direct graph reachability -- see
    `label_loop_carried_edges`."""
    control_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("flow") == 0]
    CG = nx.DiGraph()
    CG.add_nodes_from(G.nodes())
    CG.add_edges_from(control_edges)

    loops = []
    for u, v in _iterative_back_edges(CG):
        # forward-reachable from header v
        fwd = set(nx.descendants(CG, v)) | {v}
        # nodes that can reach back-edge source u
        back = set(nx.ancestors(CG, u)) | {u}
        body = fwd & back
        if v not in body:
            body.add(v)
        header_dist = nx.single_source_shortest_path_length(CG.subgraph(body), v)
        block_dist = {}
        for n, dist in header_dist.items():
            blk = G.nodes[n].get("block")
            if blk not in block_dist or dist < block_dist[blk]:
                block_dist[blk] = dist
        loops.append((v, u, body, block_dist))
    return loops


def label_loop_carried_edges(G, loops):
    """Returns set of (a, b) DATA edges that are loop-carried-dependency
    per the heuristic described in this module's docstring. Membership and
    ordering are resolved at `block` granularity (see `find_natural_loops`)
    so this correctly covers DATA edges that pass through VARIABLE/CONSTANT
    nodes, not just direct INSTRUCTION-INSTRUCTION edges."""
    lc_edges = set()
    for header, back_src, body, block_dist in loops:
        body_blocks = set(block_dist.keys())
        for a, b, d in G.edges(data=True):
            if d.get("flow") != 1:  # DATA only
                continue
            ba = G.nodes[a].get("block")
            bb = G.nodes[b].get("block")
            if ba not in body_blocks or bb not in body_blocks:
                continue
            da, db = block_dist[ba], block_dist[bb]
            if da > db:  # strictly backward: source occurs later in the loop body than target
                lc_edges.add((a, b))
    return lc_edges


def find_memory_alias_pairs(G, max_pairs_per_graph=200, seed=0):
    """Returns set of frozenset({a, b}) node-id pairs flagged as
    memory-alias per this module's docstring heuristic."""
    data_preds = collections.defaultdict(list)
    for a, b, d in G.edges(data=True):
        if d.get("flow") == 1:
            data_preds[b].append(a)

    def origin_set(node, max_depth=2):
        seen = {node}
        frontier = [node]
        origins = set()
        for _ in range(max_depth):
            next_frontier = []
            for n in frontier:
                for p in data_preds.get(n, []):
                    if p in seen:
                        continue
                    seen.add(p)
                    attrs = G.nodes[p]
                    if attrs.get("type") == 1 or attrs.get("text") in POINTER_ORIGIN_OPS:
                        origins.add(p)
                    else:
                        next_frontier.append(p)
            frontier = next_frontier
        return origins

    mem_nodes = [n for n, d in G.nodes(data=True) if d.get("type") == 0 and d.get("text") in MEM_OPS]
    node_origins = {n: origin_set(n) for n in mem_nodes}

    pairs = set()
    for i, a in enumerate(mem_nodes):
        oa = node_origins[a]
        if not oa:
            continue
        for b in mem_nodes[i + 1:]:
            if oa & node_origins[b]:
                pairs.add(frozenset((a, b)))

    if len(pairs) > max_pairs_per_graph:
        rng = random.Random(seed)
        pairs = set(rng.sample(sorted(pairs, key=lambda p: tuple(sorted(p))), max_pairs_per_graph))
    return pairs
