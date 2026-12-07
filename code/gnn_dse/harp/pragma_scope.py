"""HARP's Neural Pragma Transformer (NPT) scope/vector construction,
read directly from repos/HARP/src/data.py's find_pragma_node/
get_pragma_numeric/fill_pragma_vector (not guessed) -- replicated
exactly, not reimplemented from a paper description.

NPT targets **pseudo-block nodes** specifically (type==4, text==
'pseudo_block', one per basic block in the extended-pseudo-block-
connected-hierarchy graph), not pragma nodes themselves and not every
node in the block. A pseudo-block node is "in scope" if its own block
contains at least one PIPELINE/PARALLEL/TILE pragma node, found via a
direct graph-neighbor search (pseudo-block nodes connect to every node
in their own block via flow=4 membership edges, so a pragma node in
the same block is always a direct neighbor).

Per-pseudo-block-node pragma vector, 4 elements:
  [0] tile factor (int, 0 if no TILE pragma in this block)
  [1] pipeline numeric: 1=off, 5=default/'' ("coarse-grained", per
      HARP's own comment), 10=flatten, 0 if no PIPELINE pragma
  [2] parallel type: 1=normal, 2=reduction, 0 if no PARALLEL pragma
  [3] parallel factor (int, 0 if no PARALLEL pragma)
"""
import re

PRAGMA_VECTOR_DIM = 4
_VECTOR_ID = {"tile": 0, "pipeline": 1, "parallel": 3}
_AUTO_RE = re.compile(r"AUTO\{([^}]+)\}", re.IGNORECASE)


def find_pragma_node(G, nid):
    """Returns {pragma_type: neighbor_node_id} for whichever of
    pipeline/parallel/tile are direct graph-neighbors of `nid`
    (a pseudo-block node) -- successors in the directed graph, matching
    the membership edges (pseudo-block <-> its block's nodes)."""
    pragma_nodes = {}
    for neighbor in G.successors(nid):
        text = G.nodes[neighbor].get("text", "")
        if text is None:
            continue
        t = text.lower()
        if t in ("pipeline", "parallel", "tile"):
            pragma_nodes[t] = neighbor
    return pragma_nodes


def get_pragma_numeric(pragma_full_text, point):
    """Returns (reduction, numeric) -- reduction in {0,1}, numeric is
    the resolved int value for this pragma's placeholder in `point`
    (HARP's own non-int-value mapping for PIPELINE: ''->5, 'off'->1,
    'flatten'->10)."""
    reduction = 0
    numeric = 0
    for tok in pragma_full_text.split(" "):
        if "REDUCTION" in tok.upper():
            reduction = 1
        m = _AUTO_RE.search(tok) if "AUTO{" in tok.upper() else None
        if m:
            auto_what = m.group(1)
            value = point.get(auto_what)
            if isinstance(value, int) and not isinstance(value, bool):
                numeric = value
            else:  # '', 'off', 'flatten' -- PIPELINE only, per HARP's own assert
                if value == "flatten":
                    numeric = 10
                elif value == "off":
                    numeric = 1
                else:
                    numeric = 5
    return reduction, numeric


def fill_pragma_vector(G, pseudo_node_id, point):
    """Returns (in_scope: bool, vector: list[float] length 4) for one
    pseudo-block node, given one design point's `point` dict."""
    neighbor_pragmas = find_pragma_node(G, pseudo_node_id)
    if not neighbor_pragmas:
        return False, [0.0, 0.0, 0.0, 0.0]
    vector = [0.0, 0.0, 0.0, 0.0]
    for pragma, nid in neighbor_pragmas.items():
        full_text = G.nodes[nid].get("full_text", "")
        reduction, numeric = get_pragma_numeric(full_text, point)
        vector[_VECTOR_ID[pragma]] = float(numeric)
        if pragma == "parallel":
            vector[_VECTOR_ID["parallel"] - 1] = 2.0 if reduction else 1.0
    return True, vector


def compute_pseudo_block_nodes(G):
    """Returns the list of pseudo-block node ids in G (type==4,
    text=='pseudo_block')."""
    return [n for n, d in G.nodes(data=True) if d.get("text") == "pseudo_block"]


# gae_T reconstruction target (GUIDANCE.md 2026-12-17): the raw per-design-
# point pragma vector HARP's own data.py builds for data.pragmas (repos/
# HARP/src/data.py lines ~385-403) -- NOT the same numeric mapping as
# fill_pragma_vector/get_pragma_numeric above (that's the NPT per-pseudo-
# block-node vector; this is a flat, whole-point vector used only as the
# gae reconstruction target). HARP's own mapping here: flatten->100,
# off->1, ''->50, else the int value as-is; sorted by pragma name; padded
# with zeros to a dataset-wide max length (21 for our 37 kernels, matching
# HARP's own reported default `init_pragma_dict = {'all': [1, 21]}`
# exactly -- confirmed by computing the real max across our kernels).
PRAGMA_POINT_VECTOR_MAX_LEN = 21


def pragma_point_vector(point, max_len=PRAGMA_POINT_VECTOR_MAX_LEN):
    values = []
    for name, value in sorted(point.items()):
        if isinstance(value, str):
            if value.lower() == "flatten":
                value = 100
            elif value.lower() == "off":
                value = 1
            elif value.lower() == "":
                value = 50
            else:
                raise ValueError(f"unexpected pragma string value: {value!r}")
        values.append(float(value))
    values.extend([0.0] * (max_len - len(values)))
    return values
