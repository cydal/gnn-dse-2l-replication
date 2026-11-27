"""Load HLSyn per-kernel ProGraML graphs (.gexf) and locate pragma nodes.

Node attributes (confirmed by direct inspection of the gexf files):
  type:  int, 0=instruction, 1=variable/constant-ish, 2=constant/type, 3=pragma
  text:  str, opcode/keyword (e.g. 'load', 'icmp', 'PIPELINE', 'TILE', 'PARALLEL')
  function: int, function id
  block: int, basic-block id
  full_text: str, present on pragma nodes, e.g. '#pragma ACCEL TILE FACTOR=auto{__TILE__L2}'

Edge attributes: flow (int: 0 control / 1 data / 2 call / 3 pragma), position (int).
"""
import re
import glob
import os
import networkx as nx

PLACEHOLDER_RE = re.compile(r"\{(__[A-Za-z0-9_]+__[A-Za-z0-9_]*)\}")
REDUCTION_VAR_RE = re.compile(r"reduction\s*=", re.IGNORECASE)
REDUCTION_RE = re.compile(r"reduction", re.IGNORECASE)

# json design-point file stem -> gexf file stem, for the one kernel whose
# names diverge between the two directories.
GRAPH_NAME_OVERRIDES = {
    "stencil": "stencil_stencil2d",
}


def kernel_names(designs_dir):
    return sorted(
        os.path.splitext(os.path.basename(f))[0]
        for f in glob.glob(os.path.join(designs_dir, "*.json"))
    )


def graph_path_for_kernel(graphs_dir, kernel):
    stem = GRAPH_NAME_OVERRIDES.get(kernel, kernel)
    path = os.path.join(graphs_dir, f"{stem}_processed_result.gexf")
    if not os.path.exists(path):
        raise FileNotFoundError(f"no graph file for kernel {kernel!r} at {path}")
    return path


def reduction_kind(full_text):
    """PARALLEL pragmas may carry a 'reduction' modifier alongside the
    FACTOR=auto{...} placeholder, e.g. '#pragma ACCEL PARALLEL reduction=D
    FACTOR=auto{__PARA__L5}' (named) or '... reduction FACTOR=auto{...}'
    (bare). Confirmed by direct inspection -- only PARALLEL pragmas in this
    corpus carry this modifier. Returns 'named', 'bare', or None."""
    if REDUCTION_VAR_RE.search(full_text):
        return "named"
    if REDUCTION_RE.search(full_text):
        return "bare"
    return None


def load_kernel_graph(graphs_dir, kernel):
    """Returns (networkx.DiGraph, pragma_nodes) where pragma_nodes is a list of
    (node_id, varname, reduction_kind) for every type==3 node that has a
    {__VAR__} placeholder in its full_text."""
    G = nx.read_gexf(graph_path_for_kernel(graphs_dir, kernel))
    pragma_nodes = []
    for n, attrs in G.nodes(data=True):
        if attrs.get("type") != 3:
            continue
        full_text = attrs.get("full_text", "")
        m = PLACEHOLDER_RE.search(full_text)
        if m is None:
            continue
        pragma_nodes.append((n, m.group(1), reduction_kind(full_text)))
    return G, pragma_nodes
