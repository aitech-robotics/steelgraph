"""Score decoded undirected centreline graphs on a common pixel grid."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

Point = tuple[float, float]
Edge = tuple[int, int]


@dataclass(frozen=True)
class Graph:
    vertices: tuple[Point, ...]
    edges: tuple[Edge, ...]

    @classmethod
    def from_json(cls, record: object) -> Graph:
        """Decode one simple graph, retaining vertex indices."""
        if not isinstance(record, dict) or set(record) != {"vertices", "edges"}:
            raise ValueError("a graph must contain vertices and edges")
        points, links = record["vertices"], record["edges"]
        if not isinstance(points, list) or not isinstance(links, list):
            raise ValueError("vertices and edges must be arrays")
        vertices = []
        for point in points:
            if (
                not isinstance(point, list)
                or len(point) != 2
                or any(type(x) not in (float, int) for x in point)
                or any(not math.isfinite(x) for x in point)
            ):
                raise ValueError("vertices must be finite numeric XY pairs")
            vertices.append((float(point[0]), float(point[1])))
        edges = set()
        for link in links:
            if (
                not isinstance(link, list)
                or len(link) != 2
                or any(type(i) is not int for i in link)
                or any(not 0 <= i < len(vertices) for i in link)
                or link[0] == link[1]
            ):
                raise ValueError("edges must join two distinct vertex indices")
            edge = undirected(*link)
            if edge in edges:
                raise ValueError(f"duplicate undirected edge {edge}")
            edges.add(edge)
        return cls(tuple(vertices), tuple(sorted(edges)))

    def rounded(self) -> Graph:
        vertices = tuple((round(x), round(y)) for x, y in self.vertices)
        return Graph(vertices, self.edges)


@dataclass(frozen=True)
class Scores:
    node_f1_15: float
    edge_f1_15: float
    apls_recall_30: float
    ged_edit_cost_15: float
    exact_graph_5: bool
    matched_nodes: int
    matched_edges: int
    missing_edges: int
    spurious_edges: int


def undirected(left: int, right: int) -> Edge:
    return (min(left, right), max(left, right))


def match_vertices(
    prediction: Graph, reference: Graph, tolerance_px: float = 15.0
) -> dict[int, int]:
    """Map predicted indices to reference indices by gated assignment."""
    if not 0 <= tolerance_px < 1e9:
        raise ValueError("tolerance must be in [0, 1e9) pixels")
    if not prediction.vertices or not reference.vertices:
        return {}
    predicted = np.asarray(prediction.vertices, dtype=np.float64)
    expected = np.asarray(reference.vertices, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        delta = predicted[:, None, :] - expected[None, :, :]
        distance = np.hypot(delta[:, :, 0], delta[:, :, 1])
    cost = np.where(distance <= tolerance_px, distance, 1e9)
    rows, cols = linear_sum_assignment(cost)
    return {int(i): int(j) for i, j in zip(rows, cols) if cost[i, j] < 1e9}


def _mapped_edges(graph: Graph, match: dict[int, int]) -> set[Edge]:
    return {
        undirected(match[i], match[j])
        for i, j in graph.edges
        if i in match and j in match
    }


def _f1(matched: int, predicted: int, expected: int) -> float:
    return 2 * matched / (predicted + expected) if predicted + expected else 0.0


def _exact(prediction: Graph, reference: Graph) -> bool:
    if len(prediction.vertices) != len(reference.vertices):
        return False
    match = match_vertices(prediction.rounded(), reference.rounded(), 5)
    # An edge-preserving bijection also preserves component counts.
    return len(match) == len(reference.vertices) and _mapped_edges(
        prediction, match
    ) == set(reference.edges)


def _adjacency(graph: Graph) -> list[list[tuple[int, float]]]:
    adjacent: list[list[tuple[int, float]]] = [[] for _ in graph.vertices]
    for left, right in graph.edges:
        weight = math.dist(graph.vertices[left], graph.vertices[right])
        adjacent[left].append((right, weight))
        adjacent[right].append((left, weight))
    return adjacent


def _shortest_paths(
    adjacent: list[list[tuple[int, float]]], source: int
) -> dict[int, float]:
    distance = {source: 0.0}
    queue = [(0.0, source)]
    while queue:
        current, node = heapq.heappop(queue)
        if current != distance[node]:
            continue
        for neighbor, weight in adjacent[node]:
            candidate = current + weight
            if candidate < distance.get(neighbor, math.inf):
                distance[neighbor] = candidate
                heapq.heappush(queue, (candidate, neighbor))
    return distance


def apls_recall(prediction: Graph, reference: Graph) -> float:
    """Average clipped path-length agreement over connected reference pairs."""
    if not reference.edges:
        return 1.0
    pred, ref = prediction.rounded(), reference.rounded()
    pred_index = {j: i for i, j in match_vertices(pred, ref, 30).items()}
    pred_adj, ref_adj = _adjacency(pred), _adjacency(ref)
    penalty = 0.0
    pairs = 0
    for left in range(len(ref.vertices)):
        wanted = _shortest_paths(ref_adj, left)
        observed = (
            _shortest_paths(pred_adj, pred_index[left])
            if left in pred_index
            else {}
        )
        for right, length in wanted.items():
            if right <= left:
                continue
            found = observed.get(pred_index.get(right, -1), math.inf)
            penalty += min(1.0, abs(found - length) / max(length, 1.0))
            pairs += 1
    return 1.0 - penalty / pairs if pairs else 1.0


def score_graph(prediction: Graph, reference: Graph) -> Scores:
    """Compute per-frame agreement using the article's scoring conventions."""
    match = match_vertices(prediction, reference)
    edge_hits = len(_mapped_edges(prediction, match) & set(reference.edges))
    pred_nodes, ref_nodes = len(prediction.vertices), len(reference.vertices)
    pred_edges, ref_edges = len(prediction.edges), len(reference.edges)
    node_cost = pred_nodes + ref_nodes - 2 * len(match)
    edge_cost = pred_edges + ref_edges - 2 * edge_hits
    normalization = ref_nodes + ref_edges
    return Scores(
        node_f1_15=_f1(len(match), pred_nodes, ref_nodes),
        edge_f1_15=_f1(edge_hits, pred_edges, ref_edges),
        apls_recall_30=apls_recall(prediction, reference),
        ged_edit_cost_15=(node_cost + edge_cost) / normalization
        if normalization
        else 0.0,
        exact_graph_5=_exact(prediction, reference),
        matched_nodes=len(match),
        matched_edges=edge_hits,
        missing_edges=ref_edges - edge_hits,
        spurious_edges=pred_edges - edge_hits,
    )
