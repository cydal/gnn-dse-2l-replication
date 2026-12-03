"""Masking-region selection and typed-edge-pair sampling for the Phase 1.5
pretraining objective (brief notes/phase1.5-brief.md section 2.3).

Masking region: one structurally coherent subgraph per training example,
chosen uniformly at random among three kinds (never individually-scattered
random nodes, per the brief's non-negotiable rule):
  - a basic block (all nodes sharing a `block` id)
  - a detected natural loop body (see programl_graph.find_natural_loops)
  - a "dataflow slice": a random node plus its DATA-edge ancestors up to
    `SLICE_HOPS` hops (approximates "a dataflow slice feeding one output
    node" -- the brief's third example)

Typed edge-pair sampling for the auxiliary loss: categories are
{no-edge, control, data, loop-carried-dependency, memory-alias} (fixed
label order 0-4, matching the brief's own listing). loop-carried-
dependency and memory-alias are rare by construction, so they're
explicitly oversampled (every detected instance up to a cap, not left to
chance uniform sampling) alongside uniformly-random pairs for the common
categories -- a deliberate stratified-sampling choice, documented in
notes/QUESTIONS.md.
"""
import random

EDGE_CATEGORIES = ["no-edge", "control", "data", "loop-carried-dependency", "memory-alias"]
CATEGORY_INDEX = {c: i for i, c in enumerate(EDGE_CATEGORIES)}

SLICE_HOPS = 3
MAX_MASK_REGION_SIZE = 64


def _blocks(G):
    by_block = {}
    for n, d in G.nodes(data=True):
        by_block.setdefault(d.get("block"), []).append(n)
    return by_block


def choose_mask_region(G, loops, rng):
    """Returns a list of node ids forming one structurally coherent region."""
    kinds = ["block"]
    if loops:
        kinds.append("loop")
    kinds.append("slice")
    kind = rng.choice(kinds)

    if kind == "loop":
        header, back_src, body, block_dist = loops[rng.randrange(len(loops))]
        region = sorted(body)
    elif kind == "block":
        by_block = _blocks(G)
        blk = rng.choice(list(by_block.keys()))
        region = by_block[blk]
    else:  # dataflow slice
        data_preds = {}
        for a, b, d in G.edges(data=True):
            if d.get("flow") == 1:
                data_preds.setdefault(b, []).append(a)
        start = rng.choice(list(G.nodes()))
        region = {start}
        frontier = [start]
        for _ in range(SLICE_HOPS):
            nxt = []
            for n in frontier:
                for p in data_preds.get(n, []):
                    if p not in region:
                        region.add(p)
                        nxt.append(p)
            frontier = nxt
        region = sorted(region)

    if len(region) > MAX_MASK_REGION_SIZE:
        region = sorted(rng.sample(region, MAX_MASK_REGION_SIZE))
    return region


def sample_edge_pairs(G, loops, lc_edges, alias_pairs, rng, n_random_pairs=48, max_rare_per_category=24):
    """Returns list of (a, b, label_idx).

    Stratified sampling for ALL five categories, not just the two rare
    ones: an earlier version only explicitly oversampled
    loop-carried-dependency/memory-alias and left plain control/data
    edges to show up by chance within the random draws below. Since real
    edges are sparse relative to all possible node pairs, that starved
    control/data of training signal in practice -- confirmed via
    eval_pretrain_quality.py: both pretraining runs learned the two
    oversampled rare classes at ~99% recall but control/data at only
    13-47% recall, worse than a coin flip for data. Fixed by sampling
    control/data edges directly from the real edge set too, same
    mechanism as the rare classes, instead of only hoping the random
    draws happen to hit them."""
    nodes = list(G.nodes())
    control_edges, data_edges = [], []
    for a, b, d in G.edges(data=True):
        flow = d.get("flow")
        if flow == 0:
            control_edges.append((a, b))
        elif flow == 1:
            data_edges.append((a, b))
        # CALL/TYPE-flow edges are left unlabeled here -- the auxiliary task
        # only covers the five categories the brief names.
    real_edges = {(a, b): CATEGORY_INDEX["control"] for a, b in control_edges}
    real_edges.update({(a, b): CATEGORY_INDEX["data"] for a, b in data_edges})

    pairs = []

    lc_list = list(lc_edges)
    rng.shuffle(lc_list)
    for a, b in lc_list[:max_rare_per_category]:
        pairs.append((a, b, CATEGORY_INDEX["loop-carried-dependency"]))

    alias_list = list(alias_pairs)
    rng.shuffle(alias_list)
    for pair in alias_list[:max_rare_per_category]:
        a, b = tuple(pair)
        pairs.append((a, b, CATEGORY_INDEX["memory-alias"]))

    rng.shuffle(control_edges)
    for a, b in control_edges[:max_rare_per_category]:
        pairs.append((a, b, CATEGORY_INDEX["control"]))

    rng.shuffle(data_edges)
    for a, b in data_edges[:max_rare_per_category]:
        pairs.append((a, b, CATEGORY_INDEX["data"]))

    for _ in range(n_random_pairs):
        a, b = rng.choice(nodes), rng.choice(nodes)
        if a == b:
            continue
        label = real_edges.get((a, b))
        if label is None:
            if frozenset((a, b)) in alias_pairs:
                continue  # already covered above, don't dilute with a 'no-edge' label
            if (a, b) in lc_edges:
                continue
            label = CATEGORY_INDEX["no-edge"]
        pairs.append((a, b, label))

    return pairs
