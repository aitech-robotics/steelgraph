"""Frame-level graph, support and connectivity metrics."""

from collections import defaultdict
from dataclasses import asdict
from typing import Any

import numpy as np

from . import _length
from ._connectivity import connectivity_metrics
from ._scoring import Graph, match_vertices, score_graph

Record = dict[str, Any]


def _ratio(hit: int, total: int) -> float | None:
    return hit / total if total else None


def _components(graph: Graph) -> list[int]:
    parents = list(range(len(graph.vertices)))

    def root(i: int) -> int:
        while parents[i] != i:
            i = parents[i]
        return i

    for a, b in graph.edges:
        parents[root(a)] = root(b)
    return [root(i) for i in range(len(parents))]


def _junctions(graph: Graph, scale: np.ndarray) -> dict[int, str]:
    neighbors = defaultdict(list)
    for a, b in graph.edges:
        neighbors[a].append(b)
        neighbors[b].append(a)
    points = np.asarray(graph.vertices).reshape(-1, 2) * scale
    limit = np.cos(np.deg2rad(155))
    kinds = {}
    for i, adj in neighbors.items():
        if len(adj) not in (3, 4):
            continue
        vectors = points[adj] - points[i]
        norms = np.linalg.norm(vectors, axis=1)
        if np.any(norms <= 1e-9):
            continue
        vectors /= norms[:, None]
        angles = vectors @ vectors.T
        if len(adj) == 3:
            kinds[i] = "T" if np.min(angles) <= limit else "Y"
        elif any(
            angles[a, b] <= limit and angles[c, d] <= limit
            for a, b, c, d in ((0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2))
        ):
            kinds[i] = "X"
    return kinds


def _errors(pred: Graph, ref: Graph, scale: np.ndarray) -> Record:
    matched = match_vertices(pred, ref)
    predicted, expected = _components(pred), _components(ref)
    errors = {
        "component_count_error": abs(len(set(predicted)) - len(set(expected))),
        "wrong_component_links": sum(
            expected[matched[a]] != expected[matched[b]]
            for a, b in pred.edges
            if a in matched and b in matched
        ),
    }
    pk, rk = _junctions(pred, scale), _junctions(ref, scale)
    for symbol in "TXY":
        p_nodes = {i for i, kind in pk.items() if kind == symbol}
        r_nodes = {i for i, kind in rk.items() if kind == symbol}
        hits = sum(matched.get(i) in r_nodes for i in p_nodes)
        errors.update(
            {
                f"junction_{symbol}_f1": _ratio(
                    2 * hits, len(p_nodes) + len(r_nodes)
                ),
                f"junction_{symbol}_reference": len(r_nodes),
                f"junction_{symbol}_predicted": len(p_nodes),
            }
        )
    return errors


def _topology(state: Record, sample: Record) -> Record:
    graph, reference = state["graph"], sample["graph"]
    pred, ref = Graph.from_json(graph), Graph.from_json(reference)
    metrics = asdict(score_graph(pred, ref))
    nodes, edges = metrics["matched_nodes"], metrics["matched_edges"]
    p, r, length = _length.graph_scores(graph, _length.geometry(reference))
    paths = connectivity_metrics(graph, reference, tolerance=5.0)
    return (
        metrics
        | _errors(pred, ref, np.asarray(sample["dimensions"]) / 448)
        | {
            "length_precision": p,
            "length_recall": r,
            "length_f1": length,
            "path_similarity": paths["bidirectional_path_similarity"],
            "reachability": paths["forward_reachability"],
            "node_precision": _ratio(nodes, len(pred.vertices)),
            "node_recall": _ratio(nodes, len(ref.vertices)),
            "edge_precision": _ratio(edges, len(pred.edges)),
            "edge_recall": _ratio(edges, len(ref.edges)),
            "reference_nodes": len(ref.vertices),
            "reference_edges": len(ref.edges),
            "predicted_nodes": len(pred.vertices),
            "predicted_edges": len(pred.edges),
        }
    )


def score_state(
    state: Record, sample: Record, cached: Record | None = None
) -> Record:
    """Score one distinct graph and optional planning supports."""
    graph, spans = state["graph"], state.get("spans")
    metrics = _topology(state, sample) if cached is None else cached
    if spans is None:
        p, r, f = (
            metrics[name]
            for name in ("length_precision", "length_recall", "length_f1")
        )
        count, contacts = len(graph["edges"]), 0
    else:
        p, r, f = _length.support_scores(
            spans, _length.geometry(sample["graph"])
        )
        count, contacts = len(spans), sum(len(s["contacts"]) for s in spans)
    return metrics | {
        "support_precision": p,
        "support_recall": r,
        "support_f1": f,
        "support_count": count,
        "retained_contacts": contacts,
        "edits": len(state.get("edits", ())),
    }
