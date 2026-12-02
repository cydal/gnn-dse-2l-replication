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


def _onehot(enc, value):
    return enc.transform(np.array([[value]], dtype=object))[0]


def base_node_features(G, encoders):
    """Static per-node [ntype|itype|ftype|btype] features, shared across all
    design points of a kernel; pragma-dependent slots are left as zero and
    filled in per design point by `apply_pragma_values`."""
    node_ids = list(G.nodes())
    node_index = {n: i for i, n in enumerate(node_ids)}
    n = len(node_ids)
    ntype_dim = len(encoders.ntype.categories_[0])
    itype_dim = len(encoders.itype.categories_[0])
    ftype_dim = len(encoders.ftype.categories_[0])
    btype_dim = len(encoders.btype.categories_[0])

    static = np.zeros((n, ntype_dim + itype_dim + ftype_dim + btype_dim), dtype=np.float32)
    for node_id, attrs in G.nodes(data=True):
        i = node_index[node_id]
        row = np.concatenate(
            [
                _onehot(encoders.ntype, attrs.get("type")),
                _onehot(encoders.itype, attrs.get("text")),
                _onehot(encoders.ftype, attrs.get("function")),
                _onehot(encoders.btype, attrs.get("block")),
            ]
        )
        static[i] = row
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


def build_node_matrix(node_ids, node_index, static, pragma_nodes, point, encoders):
    """static: (N, ntype+itype+ftype+btype). Returns (N, 158) full feature matrix."""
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
    srcs, dsts, attrs_rows = [], [], []
    for u, v, attrs in G.edges(data=True):
        srcs.append(node_index[u])
        dsts.append(node_index[v])
        attrs_rows.append(
            np.concatenate(
                [
                    _onehot(encoders.flow, attrs.get("flow")),
                    _onehot(encoders.position, attrs.get("position")),
                ]
            )
        )
    edge_index = np.array([srcs, dsts], dtype=np.int64)
    edge_attr = np.stack(attrs_rows).astype(np.float32) if attrs_rows else np.zeros(
        (0, encoders.edge_dim), dtype=np.float32
    )
    return edge_index, edge_attr
