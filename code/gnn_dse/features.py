"""Node/edge feature construction, replicating GNN-DSE's extended-ProGraML
encoding (confirmed against UCLA-VAST's reference implementation).

Node feature layout (158-dim total on the SDX/v18 kernel set used here,
exactly matching the HLSyn paper's own Table 3: #nt=4, #pt=7, #it=82,
#ft=8, #bt=56 for SDX/V1):
  [ ntype(4) | ptype(7) | numeric(1) | itype(82) | ftype(8) | btype(56) ]

- ntype: one-hot of the gexf 'type' attribute (instruction/var/const/pragma).
- itype: one-hot of the gexf 'text' attribute (opcode/keyword vocabulary).
- ftype: one-hot of the gexf 'function' attribute.
- btype: one-hot of the gexf 'block' attribute.
- ptype: one-hot pragma-shape category, computed per design point. Derived
  by direct inspection of every point dict in the v18 dataset: pragma
  parameter values are either an int (PARALLEL/TILE factors, and some PIPE
  values) or one of the literal strings '', 'flatten', 'off' (PIPE only).
  PARALLEL pragmas may additionally carry a 'reduction'/'reduction=X'
  modifier, which gets its own category rather than falling into the
  generic int-valued bucket (see graphs.reduction_kind) -- missing this
  initially undercounted ptype at 5 categories (156-dim total) and caused
  a real replication-gate failure; see git history.
  Categories: 'None' (non-pragma node), 'AUTO{<>}' (int-valued pragma),
  '', 'flatten', 'off', 'REDUCTION' (bare), 'REDUCTION_VAR' (named).
- numeric: the raw int value when the pragma parameter is an int, else 0.

Edge feature layout: [ onehot(flow) | onehot(position) ], vocab fit on the
actual corpus of graphs used.
"""
from dataclasses import dataclass, field

import numpy as np
from sklearn.preprocessing import OneHotEncoder

from graphs import load_kernel_graph

PTYPE_CATEGORIES = ["None", "AUTO{<>}", "", "flatten", "off", "REDUCTION", "REDUCTION_VAR"]
PTYPE_INDEX = {c: i for i, c in enumerate(PTYPE_CATEGORIES)}


def _fit_ohe(values):
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    enc.fit(np.array(sorted(set(values)), dtype=object).reshape(-1, 1))
    return enc


@dataclass
class GraphEncoders:
    ntype: OneHotEncoder
    itype: OneHotEncoder
    ftype: OneHotEncoder
    btype: OneHotEncoder
    flow: OneHotEncoder
    position: OneHotEncoder

    @property
    def node_dim(self):
        return (
            len(self.ntype.categories_[0])
            + len(PTYPE_CATEGORIES)
            + 1
            + len(self.itype.categories_[0])
            + len(self.ftype.categories_[0])
            + len(self.btype.categories_[0])
        )

    @property
    def edge_dim(self):
        return len(self.flow.categories_[0]) + len(self.position.categories_[0])


def fit_encoders_from_graphs(graphs):
    """Fit one-hot encoders over the union of an arbitrary iterable of
    networkx.DiGraph (same attribute convention as graphs.py). Pulled out
    of `fit_encoders` below so it can be reused on a different corpus
    (e.g. Phase 1.5's pretraining graphs) without re-deriving this logic --
    see code/gnn_dse/pretrain/fit_pretrain_vocab.py."""
    ntypes, itypes, ftypes, btypes, flows, positions = [], [], [], [], [], []
    for G in graphs:
        for _, attrs in G.nodes(data=True):
            ntypes.append(attrs.get("type"))
            itypes.append(attrs.get("text"))
            ftypes.append(attrs.get("function"))
            btypes.append(attrs.get("block"))
        for _, _, attrs in G.edges(data=True):
            flows.append(attrs.get("flow"))
            positions.append(attrs.get("position"))

    return GraphEncoders(
        ntype=_fit_ohe(ntypes),
        itype=_fit_ohe(itypes),
        ftype=_fit_ohe(ftypes),
        btype=_fit_ohe(btypes),
        flow=_fit_ohe(flows),
        position=_fit_ohe(positions),
    )


def fit_encoders(graphs_dir, kernels):
    """Fit one-hot encoders over the union of all graphs for `kernels`."""
    graph_cache = {}
    graphs = []
    for kernel in kernels:
        G, pragma_nodes = load_kernel_graph(graphs_dir, kernel)
        graph_cache[kernel] = (G, pragma_nodes)
        graphs.append(G)
    encoders = fit_encoders_from_graphs(graphs)
    return encoders, graph_cache


def base_node_features(G, encoders, structural_features=False, critical_path_feature=False, ii_estimate_feature=False):
    """Static per-node [ntype|itype|ftype|btype|(structural)] features,
    shared across all design points of a kernel; pragma-dependent slots
    are left as zero and filled in per design point by
    `apply_pragma_values`.

    Batch-transforms each field across all of a graph's nodes in one
    `OneHotEncoder.transform` call per field, instead of one call per
    node -- mathematically identical (same encoder, same values, just
    batched), but calling `transform` once per node made this the
    dominant cost once Phase 1.5's pretraining corpus needed a much
    larger vocabulary than HLSyn's own (itype 82 -> 4265 categories):
    profiled at 4.4s/graph before this change, parsing the same graph's
    protobuf took 2.8ms. Verified identical output to the one-call-per-node
    version on real graphs at both vocab sizes before trusting it, since
    this is shared Phase 1 code.

    `structural_features`, if True, appends 3 extra columns (see
    structural_features.py) -- off by default, so every existing caller's
    output width is completely unaffected. Appended at the *end* so
    build_node_matrix's `static[:, ntype_dim:]` slice (which assumes
    everything after ntype is itype/ftype/btype, inserting ptype in
    between) still works unchanged -- these 3 columns just ride along
    inside that same trailing slice."""
    node_ids = list(G.nodes())
    node_index = {n: i for i, n in enumerate(node_ids)}
    n = len(node_ids)

    types = np.empty((n, 1), dtype=object)
    texts = np.empty((n, 1), dtype=object)
    functions = np.empty((n, 1), dtype=object)
    blocks = np.empty((n, 1), dtype=object)
    for node_id, attrs in G.nodes(data=True):
        i = node_index[node_id]
        types[i, 0] = attrs.get("type")
        texts[i, 0] = attrs.get("text")
        functions[i, 0] = attrs.get("function")
        blocks[i, 0] = attrs.get("block")

    blocks_to_concat = [
        encoders.ntype.transform(types),
        encoders.itype.transform(texts),
        encoders.ftype.transform(functions),
        encoders.btype.transform(blocks),
    ]
    if structural_features:
        from structural_features import compute_structural_features

        blocks_to_concat.append(compute_structural_features(G))
    if critical_path_feature or ii_estimate_feature:
        from domain_features import compute_critical_path, compute_ii_estimate, find_natural_loops

        loops = find_natural_loops(G)
        cp = compute_critical_path(G, loops=loops)
        if critical_path_feature:
            blocks_to_concat.append(cp.reshape(-1, 1))
        if ii_estimate_feature:
            blocks_to_concat.append(compute_ii_estimate(G, loops=loops, critical_path=cp).reshape(-1, 1))

    static = np.concatenate(blocks_to_concat, axis=1).astype(np.float32)
    return node_ids, node_index, static


def pragma_value_to_ptype_numeric(value, reduction=None):
    """value is the raw entry from a design's `point` dict (int or str).
    reduction is 'named'/'bare'/None, from graphs.reduction_kind -- a
    PARALLEL pragma's reduction modifier takes priority over the plain
    AUTO{<>}/literal categorization (confirmed: only PARALLEL pragmas with
    FACTOR=auto{...} carry this modifier in this corpus, and the FACTOR
    value is always an int when present)."""
    if isinstance(value, bool):
        # json bools are a subtype of int in python; HLSyn point values are
        # never actually bool, but guard anyway.
        value = int(value)
    numeric = float(value) if isinstance(value, int) else 0.0
    if reduction == "named":
        return "REDUCTION_VAR", numeric
    if reduction == "bare":
        return "REDUCTION", numeric
    if isinstance(value, int):
        return "AUTO{<>}", numeric
    if value in PTYPE_INDEX:
        return value, 0.0
    # unseen literal string pragma value; fall back to the 'off' bucket's
    # semantics (treated as unknown by handle_unknown='ignore' downstream).
    return "None", 0.0


def build_node_matrix(node_ids, node_index, static, pragma_nodes, point, encoders, numeric_normalizer=None):
    """static: (N, ntype+itype+ftype+btype). Returns (N, 158) full feature matrix.

    `numeric_normalizer`, if given, is a (mean, std) pair -- Phase 1.5
    (GUIDANCE.md 2026-12-11, variant 2): z-score normalize the raw
    numeric pragma-value slot (currently concatenated unnormalized,
    e.g. a TILE/PARALLEL factor like 1, 2, 4, 8, ... sitting right next
    to 0/1 one-hot columns), fit on the training split only (see
    dataset.py's fit_numeric_normalizer) and applied uniformly to every
    split. Off by default (None), so every existing caller is
    completely unaffected."""
    n = static.shape[0]
    ptype_dim = len(PTYPE_CATEGORIES)
    ptype_numeric = np.zeros((n, ptype_dim + 1), dtype=np.float32)
    ptype_numeric[:, PTYPE_INDEX["None"]] = 1.0  # default: non-pragma node

    for node_id, varname, reduction in pragma_nodes:
        i = node_index[node_id]
        ptype_numeric[i] = 0.0
        ptype_cat, numeric = pragma_value_to_ptype_numeric(point.get(varname), reduction)
        ptype_numeric[i, PTYPE_INDEX[ptype_cat]] = 1.0
        ptype_numeric[i, ptype_dim] = numeric

    if numeric_normalizer is not None:
        mean, std = numeric_normalizer
        ptype_numeric[:, ptype_dim] = (ptype_numeric[:, ptype_dim] - mean) / std

    ntype_dim = len(encoders.ntype.categories_[0])
    itype_dim = len(encoders.itype.categories_[0])
    x = np.concatenate(
        [
            static[:, :ntype_dim],
            ptype_numeric,
            static[:, ntype_dim:],
        ],
        axis=1,
    )
    return x.astype(np.float32)


def build_edge_index_attr(G, node_index, encoders):
    """Batch-transformed the same way base_node_features is -- see its
    docstring for why and how this was verified."""
    srcs, dsts, flows, positions = [], [], [], []
    for u, v, attrs in G.edges(data=True):
        srcs.append(node_index[u])
        dsts.append(node_index[v])
        flows.append(attrs.get("flow"))
        positions.append(attrs.get("position"))
    edge_index = np.array([srcs, dsts], dtype=np.int64)
    if flows:
        flow_arr = np.array(flows, dtype=object).reshape(-1, 1)
        position_arr = np.array(positions, dtype=object).reshape(-1, 1)
        edge_attr = np.concatenate(
            [encoders.flow.transform(flow_arr), encoders.position.transform(position_arr)],
            axis=1,
        ).astype(np.float32)
    else:
        edge_attr = np.zeros((0, encoders.edge_dim), dtype=np.float32)
    return edge_index, edge_attr


TYPED_EDGE_CATEGORIES = ["control", "data", "loop_carried", "alias"]
TYPED_EDGE_DIM = len(TYPED_EDGE_CATEGORIES)


def build_edge_index_attr_typed(G, node_index, encoders, lc_edges, alias_pairs):
    """Phase 1.5, Track B item 1 (GUIDANCE.md 2026-12-12): extends
    build_edge_index_attr's [flow onehot | position onehot] edge_attr
    with 4 more explicit typed-edge columns [control | data |
    loop_carried | alias] fed directly into the message-passing layer
    as a first-class input feature -- not a pretraining/classification
    target, unlike the closed thread's reuse of the same underlying
    heuristics (pretrain/programl_graph.py's label_loop_carried_edges/
    find_memory_alias_pairs, reused here as-is, not reimplemented).

    `lc_edges`/`alias_pairs` are the SAME heuristic outputs the closed
    thread's auxiliary edge-classification task used:
    `lc_edges` (set of (a, b) node-id pairs): a DATA edge already
      present in G, flagged loop_carried=1 in addition to data=1 (not
      instead of -- it's still a data edge, just a special kind).
    `alias_pairs` (set of frozenset({a, b}) node-id pairs): these are
      NOT necessarily existing edges in G (memory-alias is an inferred
      relationship between two memory ops that may have no direct graph
      edge at all) -- so unlike loop_carried, representing this as an
      edge *feature* requires adding NEW edges to the graph connecting
      each aliased pair (both directions, since GNN message passing is
      directional and alias is symmetric). These synthetic edges carry
      no native flow/position meaning, so their flow/position columns
      are zeroed (documented padding, not a meaningful "no-flow"
      category) -- only the alias one-hot column is populated.
    """
    srcs, dsts, flows, positions, control_col, data_col, lc_col, alias_col = [], [], [], [], [], [], [], []
    for u, v, attrs in G.edges(data=True):
        srcs.append(node_index[u])
        dsts.append(node_index[v])
        flows.append(attrs.get("flow"))
        positions.append(attrs.get("position"))
        is_control = 1.0 if attrs.get("flow") == 0 else 0.0
        is_data = 1.0 if attrs.get("flow") == 1 else 0.0
        is_lc = 1.0 if is_data and (u, v) in lc_edges else 0.0
        control_col.append(is_control)
        data_col.append(is_data)
        lc_col.append(is_lc)
        alias_col.append(0.0)

    n_native = len(srcs)
    for pair in alias_pairs:
        a, b = tuple(pair)
        for u, v in [(a, b), (b, a)]:
            if u not in node_index or v not in node_index:
                continue
            srcs.append(node_index[u])
            dsts.append(node_index[v])
            flows.append(None)
            positions.append(None)
            control_col.append(0.0)
            data_col.append(0.0)
            lc_col.append(0.0)
            alias_col.append(1.0)

    edge_index = np.array([srcs, dsts], dtype=np.int64)
    if n_native > 0:
        flow_arr = np.array(flows[:n_native], dtype=object).reshape(-1, 1)
        position_arr = np.array(positions[:n_native], dtype=object).reshape(-1, 1)
        native_flow_pos = np.concatenate(
            [encoders.flow.transform(flow_arr), encoders.position.transform(position_arr)], axis=1,
        ).astype(np.float32)
    else:
        native_flow_pos = np.zeros((0, len(encoders.flow.categories_[0]) + len(encoders.position.categories_[0])), dtype=np.float32)
    n_alias = len(srcs) - n_native
    alias_flow_pos = np.zeros((n_alias, native_flow_pos.shape[1]), dtype=np.float32)
    flow_pos = np.concatenate([native_flow_pos, alias_flow_pos], axis=0)

    typed_cols = np.stack([control_col, data_col, lc_col, alias_col], axis=1).astype(np.float32)
    edge_attr = np.concatenate([flow_pos, typed_cols], axis=1)
    return edge_index, edge_attr
