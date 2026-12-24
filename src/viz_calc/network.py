"""Networks and flows (optional dependencies: ``networkx``, ``plotly``)."""

from __future__ import annotations

import heapq
import html
import math
from fractions import Fraction
from itertools import count
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.patches import Patch

from ._core import (
    NEUTRAL,
    VizResult,
    _sorted,
    abbreviate,
    check_cartesian,
    check_choice,
    check_dataframe,
    check_distinct,
    check_has_values,
    check_labels,
    check_numeric,
    check_seed,
    cleanup_on_error,
    foreground,
    level_label,
    palette,
    require,
    safe_sum,
    text_color,
)

__all__ = ["network_map", "sankey"]


def _plotly_text(value: object) -> str:
    """*value* (a node) as text that Plotly shows as written, worded as :func:`level_label` words it.

    Plotly reads labels and hover text as a subset of HTML, so a node named
    ``<a href=...>`` would become a link; ``&``, ``<`` and ``>`` are escaped
    and Plotly turns them back into the characters.
    """
    return html.escape(level_label(value), quote=False)


_PRIME = 2**127 - 1  # a Mersenne prime: path lengths are compared exactly through their residues modulo it


def _exact_weights(values: np.ndarray) -> list[Fraction] | None:
    """Exact values for weights that cannot have been rounded when stored, else ``None``.

    Integers qualify, and so do floats that print exactly as stored and could
    not be the rounding of another number with as few digits: integers below
    2**(mantissa bits + 1) (16,777,216 for float32; float32 16,800,009 is
    stored as 16,800,008) and fractions of at most the type's decimal
    precision (``0.125``, ``1001.5``). Other floats (``0.3``, ``73/9``,
    ``count/438``, float32 ``1000000.25``) may stand for a value the type
    cannot hold, and which one was meant is ambiguous, so the column uses the
    tolerant comparison instead.
    """
    out = []
    for v in values:
        if isinstance(v, (bool, np.bool_, int, np.integer)):
            out.append(Fraction(int(v)))
            continue
        if not isinstance(v, np.floating):
            return None
        info = np.finfo(v.dtype)
        text = np.format_float_positional(v, unique=True, trim="-")
        stored = Fraction(*v.as_integer_ratio())
        if stored != Fraction(text):
            return None
        if stored.denominator == 1:
            if abs(stored) >= 2 ** (info.nmant + 1):
                return None
        elif len(text.lstrip("-").replace(".", "").strip("0")) > info.precision:
            return None
        out.append(stored)
    return out


def _rounding_tolerance(dtype) -> float:
    """Relative rounding error of path lengths built from weights of this type: 4 machine epsilons.

    float32 and float16 hold only ~7 and ~3 significant digits, so a value
    entered and then rescaled can be off by a whole epsilon, and two equal
    paths by two; four leave a margin. The floor of 64 float64 epsilons covers
    the additions along a path.
    """
    eps = np.finfo(dtype).eps if np.dtype(dtype).kind == "f" else 0.0
    return max(64 * float(np.finfo(np.float64).eps), 4 * float(eps))


def _exact_distance(v, preds: dict, value: dict) -> Fraction:
    """Exact distance to v, summed along its first predecessors back to a node whose distance is known."""
    chain = []
    while v not in value:
        chain.append(v)
        v = preds[v][0][0]
    for u in reversed(chain):
        p, q = preds[u][0]
        value[u] = value[p] + q
    return value[chain[0]] if chain else value[v]


def _rational_shortest_paths(start: dict, into: dict) -> tuple[list, dict]:
    """Dijkstra in exact rational arithmetic from tentative distances *start*: nodes in order, and their distances.

    *into* maps each node to its in-edges ``(v, exact length)``.
    """
    out: dict = {}
    for w, edges in into.items():
        for v, q in edges:
            out.setdefault(v, []).append((w, q))
    counter = count()
    value, done, order = dict(start), set(), []
    heap = [(d, next(counter), v) for v, d in start.items()]
    heapq.heapify(heap)
    while heap:
        d, _, v = heapq.heappop(heap)
        if v in done:
            continue
        done.add(v)
        order.append(v)
        for w, q in out.get(v, []):
            if w not in value or d + q < value[w]:
                value[w] = d + q
                heapq.heappush(heap, (value[w], next(counter), w))
    return order, value


def _weighted_betweenness(G, distance: dict, rel_tol: float = 1e-10, rounding: float = 0.0,
                          exact: dict | None = None) -> dict:
    """Brandes' betweenness centrality with ties decided on the true shortest distance.

    ``distance[(u, v)]`` is the float length of edge u→v (for undirected
    graphs, both orientations are present); edges missing from it are not
    traversed. For each source, Dijkstra first finds the shortest distances,
    which do not depend on edge order. Then v is a predecessor of w on a
    shortest path when ``dist[v] < dist[w]`` and ``dist[v] + len(v, w)`` is
    tied with ``dist[w]``:

    * with *exact* (a dict of the same edges' exact :class:`~fractions.Fraction`
      lengths), a tie means exactly equal. Floats narrow the candidates to
      paths within 1e-11 of the shortest (more than float64 rounding over
      thousands of hops); their exact lengths are then compared through
      residues modulo the prime 2**127 - 1, and in rational arithmetic only
      when two candidates really differ. This costs about as much as the float
      version, unlike rational arithmetic throughout, whose denominators grow
      along every path. Where an edge is too short for float64 to separate its
      two ends, only the run of nodes whose distances floats cannot tell apart
      is ordered by Dijkstra in rational arithmetic.
    * otherwise, ``dist[v] + len(v, w)`` may exceed ``dist[w]`` by
      ``max(rounding, min(rel_tol, len(v, w) / (4 * dist[w]))) * dist[w]``:
      paths equal up to a relative *rel_tol* (1e-10, as in igraph) count as
      equally short (0.3, 73/9, count/total shares), but that slack is at
      most a quarter of the edge being tested (the path's last edge), so that
      edge is never absorbed; a hop earlier on the path that is shorter than
      *rel_tol* of the path can be. Only differences within the weights' own
      *rounding* error, which low-precision floats cannot resolve, always
      tie. An edge too short for
      float64 to add to ``dist[v]`` leaves its ends at the same float
      distance; each such run of nodes is ordered by Dijkstra in rational
      arithmetic over those edges, from the nodes entered from outside the
      run, and the same rule on that scale picks the predecessors inside it.

    A path longer than the largest float raises :class:`ValueError`. The
    result does not depend on row order or on edges elsewhere. Normalized as
    in NetworkX: by 1/((n-1)(n-2)).

    References
    ----------
    Brandes, U. (2001). A faster algorithm for betweenness centrality.
    *Journal of Mathematical Sociology*, 25(2), 163–177.
    """
    nodes = list(G)
    n = len(nodes)
    index = {v: i for i, v in enumerate(nodes)}  # nodes are numbered, so per-source state is held in lists
    out = [[(index[w], distance[(v, w)]) for w in G[v] if (v, w) in distance] for v in nodes]
    if exact is not None:
        into = [[] for _ in nodes]  # w -> [(v, float length, exact length, residue)]
        for (v, w), q in exact.items():
            into[index[w]].append((index[v], distance[(v, w)], q,
                                   q.numerator * pow(q.denominator, -1, _PRIME) % _PRIME))
        # the same edges as arrays, grouped by w in the order of into[w], so each source tests them all at once
        tail = np.array([v for edges in into for v, *_ in edges], dtype=np.intp)
        head = np.repeat(np.arange(n), [len(edges) for edges in into])
        length = np.array([x for edges in into for _, x, _, _ in edges], dtype=float)
        exact_edges = [(v, q, r) for edges in into for v, _, q, r in edges]
        first = np.cumsum([0] + [len(edges) for edges in into])
    else:
        tail = np.repeat(np.arange(n), [len(edges) for edges in out])
        head = np.array([w for edges in out for w, _ in edges], dtype=np.intp)
        length = np.array([x for edges in out for _, x in edges], dtype=float)
    heappush, heappop = heapq.heappush, heapq.heappop
    bc = [0.0] * n
    for s in range(n):
        dist, found, done = [None] * n, [s], [False] * n  # found: the nodes in the order Dijkstra first reaches them
        dist[s] = 0.0
        heap, counter = [(0.0, 0, s)], 1
        while heap:  # 1. shortest distances
            d, _, v = heappop(heap)
            if done[v]:
                continue
            done[v] = True
            for w, x in out[v]:
                new = d + x
                old = dist[w]
                if old is None:
                    found.append(w)
                elif new >= old:
                    continue
                dist[w] = new
                heappush(heap, (new, counter, w))
                counter += 1
        order = sorted(found, key=dist.__getitem__)  # predecessors are closer (or ordered within a float-tied run below)
        if math.isinf(dist[order[-1]]):  # every overflowed length would tie with every other
            raise ValueError("a shortest path is longer than the largest float (its 1/weight edge lengths add up "
                             "past it); multiply the weights by a constant, which leaves betweenness unchanged")
        at = np.full(n, np.inf)
        at[found] = [dist[v] for v in found]
        dv, dw = at[tail], at[head]
        reached = (dv < np.inf) & (dw < np.inf)
        preds = [()] * n  # 2. predecessors on the shortest paths
        if exact is None:
            # The same float operations as on Python floats, edge by edge; overflow gives inf, as it does there.
            # Beyond the data's own rounding, the slack is at most a quarter of the edge being tested.
            with np.errstate(over="ignore", invalid="ignore"):
                slack = np.maximum(rounding * dw, np.minimum(rel_tol * dw, 0.25 * length))
                hits = np.flatnonzero(reached & (dv < dw) & (dv + length <= dw + slack))
                tiny = (reached & (dv == dw) & (dv + length == dw)).any()  # too short to change the float sum
            position = np.empty(n, dtype=np.intp)
            position[found] = np.arange(len(found))
            hits = hits[np.argsort(position[tail[hits]], kind="stable")]  # preds[w] in the order found has them
            for v, w in zip(tail[hits].tolist(), head[hits].tolist(), strict=True):
                if preds[w]:
                    preds[w].append(v)
                else:
                    preds[w] = [v]
            rank: dict = {}
            runs: dict = {}  # nodes at the same float distance, per distance
            if tiny:
                for v in found:
                    runs.setdefault(dist[v], []).append(v)
            for run in runs.values():
                inside = {u: [] for u in run}
                members = set(run)
                for v in run:
                    for w, x in out[v]:
                        if w in members and dist[v] + x == dist[w]:  # too short to change the float sum
                            inside[w].append((v, Fraction(x)))
                if not any(inside.values()):
                    continue
                # an edge too short for float64 to add to the path length: floats cannot order its ends, so order
                # the run by exact distances from where it is entered, with the same tie rule on that scale
                start = {u: Fraction(0) for u in run if preds[u]}
                ranked, offset = _rational_shortest_paths(start, inside)
                for u in ranked:
                    for v, q in inside[u]:
                        slack_q = max(Fraction(rounding) * offset[u], min(Fraction(rel_tol) * offset[u], q / 4))
                        if v in offset and offset[v] < offset[u] and offset[v] + q <= offset[u] + slack_q:
                            if preds[u]:
                                preds[u].append(v)
                            else:
                                preds[u] = [v]
                rank.update((u, i) for i, u in enumerate(ranked))
            if rank:
                order = sorted(found, key=lambda v: (dist[v], rank.get(v, -1)))
        else:
            with np.errstate(over="ignore"):
                close = reached & (dv + length <= dw * (1 + 1e-11))
            unresolved = set(head[close & (dv >= dw)].tolist())  # has an in-edge too short for floats to resolve
            near_at = np.flatnonzero(close & (dv < dw))
            near_from = np.searchsorted(near_at, first).tolist()  # near_at[near_from[w]:near_from[w + 1]] end at w
            near_at = near_at.tolist()
            exact_preds: dict = {}  # w -> [(v, exact length)]
            residue, value, exact_order, i = {s: 0}, {s: Fraction(0)}, [s], 1
            while i < len(order):
                w = order[i]
                if w in unresolved:
                    # an edge too short for float64 to resolve against the path: floats cannot order its ends, so
                    # order this run of nodes that floats cannot separate in exact arithmetic
                    j = i + 1
                    while j < len(order) and dist[order[j]] <= dist[order[j - 1]] * (1 + 1e-11):
                        j += 1
                    run = set(order[i:j])
                    # in the order of the set of the nodes themselves, which breaks ties in the heap of
                    # _rational_shortest_paths
                    members = [index[u] for u in set([nodes[k] for k in order[i:j]])]
                    close_run = {u: [(v, q) for v, x, q, _ in into[u]
                                     if v in run or (v in residue and dist[v] + x <= dist[u] * (1 + 1e-11))]
                                 for u in members}
                    start = {u: min(_exact_distance(v, exact_preds, value) + q for v, q in edges if v not in run)
                             for u, edges in close_run.items() if any(v not in run for v, _ in edges)}
                    inside = {u: [(v, q) for v, q in edges if v in run] for u, edges in close_run.items()}
                    ranked, exact_value = _rational_shortest_paths(start, inside)
                    value.update(exact_value)
                    for u in ranked:
                        exact_preds[u] = [(v, q) for v, q in close_run[u] if value[v] + q == value[u]]
                        preds[u] = [v for v, _ in exact_preds[u]]
                        residue[u] = value[u].numerator * pow(value[u].denominator, -1, _PRIME) % _PRIME
                    exact_order += ranked
                    i = j
                    continue
                candidates = near_at[near_from[w]:near_from[w + 1]]
                if len(candidates) == 1:  # nothing to compare
                    v, q, r = exact_edges[candidates[0]]
                    exact_preds[w], preds[w], residue[w] = [(v, q)], [v], (residue[v] + r) % _PRIME
                else:
                    near = [(v, q, (residue[v] + r) % _PRIME) for v, q, r in map(exact_edges.__getitem__, candidates)]
                    if len({r for *_, r in near}) > 1:  # candidates that really differ: keep the exactly shortest
                        totals = [_exact_distance(v, exact_preds, value) + q for v, q, _ in near]
                        value[w] = min(totals)
                        near = [c for c, t in zip(near, totals, strict=True) if t == value[w]]
                    exact_preds[w] = [(v, q) for v, q, _ in near]
                    preds[w] = [v for v, _, _ in near]
                    residue[w] = near[0][2]
                exact_order.append(w)
                i += 1
            order = exact_order
        sigma = [0.0] * n
        sigma[s] = 1.0
        for w in order:
            if w != s:
                sigma[w] = sum([sigma[v] for v in preds[w]])
        delta = [0.0] * n  # 3. Brandes accumulation
        for w in reversed(order):
            if sigma[w] > 0:
                sigma_w, through_w = sigma[w], 1 + delta[w]
                for v in preds[w]:
                    delta[v] += sigma[v] / sigma_w * through_w
            if w != s:
                bc[w] += delta[w]
    scale = 1 / ((n - 1) * (n - 2)) if n > 2 else 0.0
    return {v: b * scale for v, b in zip(nodes, bc, strict=True)}


@cleanup_on_error
def network_map(
    data: pd.DataFrame,
    source: str,
    target: str,
    weight: str | None = None,
    directed: bool = False,
    communities: bool = True,
    size_by: Literal["degree", "strength", "betweenness"] = "degree",
    labels: bool = True,
    interactive: bool = False,
    seed: int = 0,
    ax: Axes | None = None,
) -> VizResult:
    """Network graph from an edge list, with centrality and community detection.

    Node metrics are computed from the graph itself: degree, strength
    (weighted degree), betweenness centrality and, if *communities* is on,
    Louvain communities (Blondel et al., 2008), using NetworkX's built-in
    implementation. Node size encodes *size_by* (``"degree"``, ``"strength"``
    or ``"betweenness"``); colour encodes community.
    The layout is seeded so it is reproducible (*seed* is ``None`` or an
    ``int`` from 0 to ``2**32 - 1``, as networkx takes it). Rows missing *source*
    or *target* are left out, whatever their weight. Repeated edges (including
    B→A after A→B in an undirected graph) are merged, summing their weights;
    missing weights raise an error. Weighted betweenness uses 1/weight as edge
    length. Weights that cannot have been rounded when stored (integers, or
    floats such as 0.5 or 1001.25 that print exactly as stored) are compared
    exactly, so equally short paths always tie. Other floats (0.3, 73/9,
    shares such as count/438) may stand for a value the type cannot hold, so
    path lengths within a relative 1e-10 of each other count as equal, as in
    igraph, unless the difference is more than a quarter of the path's last
    edge. The cap applies to the last edge only, so a path with an extra hop
    earlier on it that is shorter than 1e-10 of the path length can still
    count as tied (in an undirected graph, possibly from one end of the path
    but not the other). float32 and float16 columns hold only ~7 and ~3
    digits, so there any difference within four machine epsilons (4.8e-7 and
    0.4%) counts as equal. The choice is made for the whole weight column,
    and the result does not depend on row order. If a shortest path's length
    (the sum of 1/weight along it) exceeds the largest float, a
    ``ValueError`` asks for the weights to be rescaled, as does a node
    strength above the largest float. If the largest weight is above ``2**256``
    or below ``2**-256``, the weights are divided or multiplied by a power of two
    for community detection and the layout, which would otherwise overflow
    or underflow to zero; this is exact and does not change modularity.
    ``info["betweenness_arithmetic"]`` says which was used and
    ``info["betweenness_tolerance"]`` gives the tolerance. For directed
    graphs, communities are found on the undirected graph with reciprocal
    weights summed. Communities are numbered from 0, largest first, and
    communities of the same size in the sorted order of their nodes. Louvain
    and the layout visit the nodes in the order they first appear in the
    rows, so with the same seed a different row order can give a different
    partition or layout.

    Node labels are black or white, whichever reads better on the node's
    colour; a label wider than its node is drawn in the axes foreground.
    Set ``interactive=True`` for a Plotly figure with hover details. Node
    names are shown there as written, not read as Plotly's HTML markup.
    An *ax* to draw into must be an ordinary (Cartesian) Axes, and cannot be
    combined with ``interactive=True``.

    References
    ----------
    Blondel, V. D., Guillaume, J.-L., Lambiotte, R., & Lefebvre, E. (2008).
    Fast unfolding of communities in large networks. *J. Stat. Mech.*, P10008.

    Brandes, U. (2001). A faster algorithm for betweenness centrality.
    *Journal of Mathematical Sociology*, 25(2), 163–177.
    """
    nx = require("networkx", "network")
    check_dataframe(data, [source, target, weight])
    check_distinct(data, source=source, target=target, weight=weight)
    check_choice("size_by", size_by, ["degree", "strength", "betweenness"])
    check_seed(seed, generators=False)  # networkx takes an int below 2**32
    if interactive and ax is not None:
        raise ValueError("network_map(interactive=True) returns a Plotly figure, which cannot be drawn into ax; "
                         "leave out ax, or draw with interactive=False")
    check_cartesian(ax)
    weighted = weight is not None  # a column may legitimately be labelled 0
    if weighted:
        if pd.api.types.is_complex_dtype(data[weight]):
            raise TypeError(f"edge weights in {weight!r} must be real numbers, not complex")
        check_numeric(data, weight)
    check_has_values(data, source, target, weight)
    # Work on plain Python objects: categorical columns, non-string labels and nullable dtypes all behave the same.
    src = data[source].to_numpy(dtype=object)
    tgt = data[target].to_numpy(dtype=object)
    keep = ~(pd.isna(src) | pd.isna(tgt))
    if not keep.any():
        raise ValueError(f"no row has both a {source!r} and a {target!r} value, so there are no edges")
    wts = data[weight].to_numpy(dtype=float, na_value=np.nan) if weighted else np.ones(len(data))
    if weighted and np.isnan(wts[keep]).any():
        raise ValueError(f"edge weights in {weight!r} contain missing values; drop or fill them first")
    if weighted and np.isinf(wts[keep]).any():
        raise ValueError(f"edge weights in {weight!r} must be finite")
    if weighted and (wts[keep] < 0).any():
        raise ValueError(f"edge weights in {weight!r} must be non-negative")
    # Repeated edges are combined (weights summed) instead of letting the last row win; each edge keeps the
    # orientation it was first seen with. Sums are exact when the weights are (see _exact_weights), otherwise
    # correctly rounded (math.fsum, so 9 x 73/9 == 73).
    numpy_dtype = getattr(data[weight].dtype, "numpy_dtype", None) if weighted else None
    if numpy_dtype is not None and pd.api.types.is_float_dtype(numpy_dtype):  # nullable Float32 -> float32 scalars
        raw = data[weight].to_numpy(dtype=numpy_dtype, na_value=np.nan)
    else:
        raw = data[weight].to_numpy() if weighted else np.ones(len(data), dtype=np.int64)
    exact_values = _exact_weights(raw[keep]) if weighted else None
    values = exact_values if exact_values is not None else [float(x) for x in wts[keep]]
    merged: dict = {}
    for u, v, w in zip(src[keep], tgt[keep], values, strict=True):
        key = (u, v) if directed else frozenset((u, v))
        if key in merged:
            merged[key][2].append(w)
        else:
            merged[key] = [u, v, [w]]
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_nodes_from(pd.unique(np.column_stack([src[keep], tgt[keep]]).ravel()))  # first-appearance order
    edge_weight = {}
    for u, v, ws in merged.values():
        G.add_edge(u, v)
        if weighted:
            try:
                total = sum(ws, Fraction(0)) if exact_values is not None else math.fsum(ws)
                G[u][v][weight] = float(total)
            except OverflowError:
                raise ValueError(f"the {weight!r} weights of the repeated edge {u!r}-{v!r} add up to more than the "
                                 "largest float") from None
            edge_weight[(u, v)] = total
    wkey = weight if weighted else None
    nodes = list(G.nodes())
    check_labels(None, nodes, where=f"in {source!r} and {target!r}")  # 1 and "1" would be two nodes, one name
    table = pd.DataFrame({"node": nodes})
    table["degree"] = [G.degree(n) for n in nodes]
    table["strength"] = [G.degree(n, weight=wkey) for n in nodes]
    if weighted and np.isinf(table["strength"]).any():
        node = table["node"][np.isinf(table["strength"])].iloc[0]
        raise ValueError(f"the {weight!r} weights at node {node!r} add up to more than the largest float; divide "
                         "the weights by a constant")
    # Louvain squares sums of strengths and the spring layout multiplies weights, so both overflow (or, for tiny
    # weights, underflow to zero) long before the weights do. Very large weights are divided, and very small ones
    # multiplied, by a power of two for them: exact, modularity is unchanged, and the layout does not depend on
    # the weights' scale at that size.
    exponent = math.frexp(max(G[u][v][weight] for u, v in G.edges()))[1] if weighted else 0
    if exponent > 256:
        scale = math.ldexp(1.0, 256 - exponent)
    elif exponent < -256:
        scale = math.ldexp(1.0, -256 - exponent)
    else:
        scale = 1.0
    # Betweenness treats weights as distances; stronger ties should be shorter, so use 1/weight; zero-weight
    # edges carry no tie and are left out. Weights stored exactly are compared exactly, so equally short paths
    # always tie; other floats, whose intended exact value cannot be known, use a relative tolerance that absorbs
    # rounding, capped by a quarter of the last edge.
    method = tolerance = None
    if weighted:
        distance, lengths = {}, {}
        for (u, v), w in edge_weight.items():
            if w > 0 and u != v:
                d = 1.0 / float(w)
                if math.isinf(d):
                    raise ValueError(f"edge weight {float(w)!r} in {weight!r} is too small to use as a distance "
                                     "(1/weight overflows)")
                q = 1 / w if exact_values is not None else None
                for e in [(u, v)] if directed else [(u, v), (v, u)]:
                    distance[e], lengths[e] = d, q
        if exact_values is not None and all(q.denominator % _PRIME for q in lengths.values()):
            method = "exact"
            bc = _weighted_betweenness(G, distance, exact=lengths)
        else:
            method = "tolerant floating-point"
            rounding = _rounding_tolerance(raw.dtype)
            tolerance = max(1e-10, rounding)
            bc = _weighted_betweenness(G, distance, rounding=rounding)
    else:
        bc = nx.betweenness_centrality(G)
    table["betweenness"] = [bc[n] for n in nodes]
    if communities:
        # Communities are found on the undirected graph; reciprocal edges A→B and B→A add their weights.
        U = nx.Graph()
        U.add_nodes_from(G)
        for u, v, d in G.edges(data=True):
            w = d[weight] * scale if weighted else 1.0
            if U.has_edge(u, v):
                U[u][v]["w"] += w
            else:
                U.add_edge(u, v, w=w)
        if U.size(weight="w") > 0:
            comms = nx.community.louvain_communities(U, weight="w", seed=None if seed is None else int(seed))
            # Numbered by size, largest first; communities of the same size in the sorted order of their nodes.
            rank = {n: i for i, n in enumerate(_sorted(nodes))}
            comms = sorted(comms, key=lambda c: (-len(c), min(rank[n] for n in c)))
            cmap = {n: i for i, c in enumerate(comms) for n in c}
            table["community"] = [cmap[n] for n in nodes]
        else:  # no positive weights: modularity is undefined
            table["community"] = 0
    else:
        table["community"] = 0
    layout = G
    if scale != 1.0:
        layout = G.copy()
        for _, _, d in layout.edges(data=True):
            d[weight] *= scale
    pos = nx.spring_layout(layout, weight=wkey, seed=None if seed is None else int(seed))
    metric = table[size_by].to_numpy(float)
    sizes = 150 + 850 * (metric - metric.min()) / (np.ptp(metric) or 1)
    ncomm = int(table["community"].max()) + 1
    # Plotly draws on its own white template, so the Matplotlib style must not turn the eighth colour white.
    with plt.rc_context({"axes.facecolor": "white"} if interactive else {}):
        cols = palette(ncomm)
    node_colors = [cols[c] for c in table["community"]]
    widths = np.ones(G.number_of_edges())
    if weighted:
        w = np.array([d[weight] for _, _, d in G.edges(data=True)], float)
        widths = 0.5 + 3.5 * (w - w.min()) / (np.ptp(w) or 1)
    info = {"graph": G, "positions": pos, "n_communities": ncomm, "betweenness_arithmetic": method,
            "betweenness_tolerance": tolerance, "duplicate_rows_merged": int(keep.sum()) - len(merged)}

    if interactive:
        go = require("plotly.graph_objects", "interactive")
        fig = go.Figure()
        marker_px = dict(zip(nodes, np.sqrt(sizes) * 1.3, strict=True))
        for (u, v), wdt in zip(G.edges(), widths, strict=True):
            if directed:  # an arrow annotation, stopping at the target marker's rim
                (x0, y0), (x1, y1) = pos[u], pos[v]
                if G.has_edge(v, u) and u != v:  # shift reciprocal arrows to their own side so both show
                    dx, dy = x1 - x0, y1 - y0
                    length = float(np.hypot(dx, dy)) or 1.0
                    ox, oy = 0.02 * dy / length, -0.02 * dx / length
                    x0, y0, x1, y1 = x0 + ox, y0 + oy, x1 + ox, y1 + oy
                fig.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y",
                                   axref="x", ayref="y", text="", showarrow=True, arrowhead=2, arrowsize=1,
                                   arrowwidth=float(wdt), arrowcolor="#aaaaaa", standoff=float(marker_px[v]) / 2)
            else:
                fig.add_trace(go.Scatter(x=[pos[u][0], pos[v][0]], y=[pos[u][1], pos[v][1]], mode="lines",
                                         line={"width": float(wdt), "color": "#aaaaaa"}, hoverinfo="skip",
                                         showlegend=False))
        hover = [f"<b>{_plotly_text(r.node)}</b><br>degree {r.degree}<br>strength {abbreviate(r.strength)}<br>"
                 f"betweenness {r.betweenness:.3f}<br>community {r.community}" for r in table.itertuples()]
        fig.add_trace(go.Scatter(x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes],
                                 mode="markers+text" if labels else "markers",
                                 text=[_plotly_text(n) for n in nodes] if labels else None,
                                 textposition="top center", hovertext=hover, hoverinfo="text", showlegend=False,
                                 marker={"size": np.sqrt(sizes) * 1.3, "color": node_colors, "line": {"width": 1, "color": "white"}}))
        fig.update_layout(template="simple_white", xaxis={"visible": False}, yaxis={"visible": False},
                          margin={"l": 10, "r": 10, "t": 40, "b": 10},
                          title={"text": f"Node size: {size_by}; colour: community"})
        return VizResult(fig, None, table, info)

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 7))
    else:
        fig = ax.figure
    if directed:  # arrows stop at the node rim; reciprocal pairs curve apart so both directions stay visible
        edges = list(G.edges())
        mutual = [G.has_edge(v, u) and u != v for u, v in edges]
        for curved in (False, True):
            chosen = [i for i, m in enumerate(mutual) if m == curved]
            if chosen:
                nx.draw_networkx_edges(G, pos, ax=ax, edgelist=[edges[i] for i in chosen],
                                       width=[widths[i] for i in chosen], edge_color="#aaaaaa", arrows=True,
                                       arrowsize=14, arrowstyle="-|>", node_size=list(sizes),
                                       nodelist=nodes, connectionstyle="arc3,rad=0.15" if curved else "arc3")
    else:
        nx.draw_networkx_edges(G, pos, ax=ax, width=widths, edge_color="#aaaaaa", arrows=False)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=sizes, node_color=node_colors, edgecolors="white")
    if labels:
        texts = nx.draw_networkx_labels(G, pos, labels={n: level_label(n) for n in nodes}, ax=ax, font_size=8)
        # A label that fits inside its node is read against the node's colour; a wider one mostly against the face.
        diameter = dict(zip(nodes, np.sqrt(sizes) * fig.dpi / 72, strict=True))  # node_size is an area in points²
        fill = dict(zip(nodes, node_colors, strict=True))
        for node, t in texts.items():
            t.set_color(text_color(fill[node]) if t.get_window_extent().width <= diameter[node] else foreground(ax))
    if communities and ncomm > 1:
        ax.legend(handles=[Patch(color=c, label=f"community {i}") for i, c in enumerate(cols)], frameon=False,
                  loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_title(f"Node size: {size_by}", loc="left", fontsize="medium", color=NEUTRAL)
    ax.axis("off")
    return VizResult(fig, ax, table, info)


@cleanup_on_error
def sankey(
    data: pd.DataFrame,
    source: str,
    target: str,
    value: str,
    title: str | None = None,
) -> VizResult:
    """Interactive Sankey diagram of flows between nodes (requires Plotly).

    Repeated source→target rows are summed; a missing source, target or flow
    value, or a negative, infinite or complex flow, raises an error (dropping
    the row would silently change the totals). The table reports each node's
    total inflow and outflow; integer totals are exact unless they could
    leave the int64 range (then they are floats), and totals beyond the
    largest float raise ``ValueError``.

    Node names are shown as written: ``<``, ``>`` and ``&`` are escaped so
    that Plotly does not read them as HTML markup. *title* is passed to
    Plotly unchanged and may use Plotly's HTML subset (``<b>``, ``<br>``,
    ``<a href=...>``).
    """
    go = require("plotly.graph_objects", "interactive")
    check_dataframe(data, [source, target, value])
    if pd.api.types.is_complex_dtype(data[value]):
        raise TypeError(f"flow values in {value!r} must be real numbers, not complex")
    check_numeric(data, value)
    check_distinct(data, source=source, target=target, value=value)
    check_has_values(data, source, target, value)
    for column in (source, target):
        missing = int(data[column].isna().sum())
        if missing:
            raise ValueError(f"{missing} row(s) have no {column!r} value; drop or fill them first")
    if data[value].isna().any():
        raise ValueError(f"flow values in {value!r} contain missing values; drop or fill them first")
    if np.isinf(data[value].to_numpy(dtype=float, na_value=np.nan)).any():  # first, so -inf is reported as infinite
        raise ValueError(f"flow values in {value!r} must be finite")
    if (data[value] < 0).any():
        raise ValueError(f"flow values in {value!r} must be non-negative")
    # safe_sum: integer totals that cannot wrap around, float16 summed in float64, an error for overflowing totals
    flows = safe_sum(data[value], [data[source], data[target]]).reset_index()
    nodes = list(pd.unique(pd.concat([flows[source], flows[target]])))
    check_labels(None, nodes, where=f"in {source!r} and {target!r}")  # 1 and "1" would be two nodes, one name
    index = {n: i for i, n in enumerate(nodes)}
    with plt.rc_context({"axes.facecolor": "white"}):  # Plotly's background, whatever the Matplotlib style
        cols = palette(len(nodes))
    fig = go.Figure(go.Sankey(
        node={"label": [_plotly_text(n) for n in nodes], "pad": 15, "thickness": 18, "color": cols},
        link={"source": flows[source].map(index), "target": flows[target].map(index), "value": flows[value],
              "color": "rgba(150,150,150,0.35)"},
    ))
    fig.update_layout(title_text=title, font_size=12)
    inflow = safe_sum(flows[value], flows[target])
    outflow = safe_sum(flows[value], flows[source])
    # get_indexer finds each node by its label; Series.get falls back to position on pandas 2 for an int node
    # missing from an object index (a step 1 next to "b")
    at_in, at_out = inflow.index.get_indexer(nodes), outflow.index.get_indexer(nodes)
    table = pd.DataFrame({"node": nodes, "inflow": [inflow.iloc[i] if i >= 0 else 0 for i in at_in],
                          "outflow": [outflow.iloc[i] if i >= 0 else 0 for i in at_out]})
    return VizResult(fig, None, table, {"flows": flows})
