"""APLS-inspired connectivity diagnostics on embedded undirected 448 px graphs.

Following SpaceNet (Van Etten et al., section 4.2, arXiv:1807.01232), compare
shortest paths from graph controls after snapping onto the opposite linework.
Controls are incident vertices and evenly spaced points at most 20 px apart
along each segment after suppressing straight degree-2 subdivisions. A snap
does not join crossing edges or bridge a gap in either graph.
"""

from collections import deque
from math import ceil

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def _segments(graph):
    xy = np.asarray(graph["vertices"], dtype=float).reshape(-1, 2)
    if not np.isfinite(xy).all():
        raise ValueError("Graph vertices must have finite coordinates")
    neighbors = [set() for _ in xy]
    for a, b in graph["edges"]:
        if not (0 <= a < len(xy) and 0 <= b < len(xy)):
            raise ValueError("Graph edge endpoint is out of range")
        if a != b:
            neighbors[a].add(b)
            neighbors[b].add(a)

    queue = deque(
        i for i, adjacent in enumerate(neighbors) if len(adjacent) == 2
    )
    while queue:
        mid = queue.popleft()
        if len(neighbors[mid]) != 2:
            continue
        a, b = sorted(neighbors[mid])
        left, right = xy[mid] - xy[a], xy[b] - xy[mid]
        scale = np.linalg.norm(left) * np.linalg.norm(right)
        cross = left[0] * right[1] - left[1] * right[0]
        if scale == 0 or left @ right <= 0 or abs(cross) > 1e-7 * scale:
            continue
        neighbors[mid].clear()
        for u, v in ((a, b), (b, a)):
            neighbors[u].remove(mid)
            neighbors[u].add(v)
            queue.append(u)

    edges = [
        (a, b)
        for a, adjacent in enumerate(neighbors)
        for b in adjacent
        if a < b
    ]
    edges.sort(key=lambda e: (sorted((tuple(xy[e[0]]), tuple(xy[e[1]]))), e))
    edges = np.asarray(edges, dtype=int).reshape(-1, 2)
    lengths = np.linalg.norm(xy[edges[:, 1]] - xy[edges[:, 0]], axis=1)
    adjacency = csr_matrix(
        (lengths, (edges[:, 0], edges[:, 1])), shape=(len(xy), len(xy))
    )
    return xy, edges, lengths, dijkstra(adjacency, directed=False)


def _controls(graph):
    xy, edges, lengths, _ = graph
    anchors = []
    seen = set()
    for index, ((a, b), length) in enumerate(zip(edges, lengths)):
        steps = max(1, ceil(length / 20.0))
        if a not in seen:
            anchors.append((index, 0.0))
        if b not in seen:
            anchors.append((index, 1.0))
        seen.update((a, b))
        anchors.extend((index, j / steps) for j in range(1, steps))
    if not anchors:
        return (
            np.empty((0, 2)),
            np.empty((0, 2)),
            np.empty(0, dtype=int),
            np.empty(0),
        )
    indices, fractions = (np.asarray(items) for items in zip(*anchors))
    indices = indices.astype(int)
    u, v = edges[indices].T
    step = xy[v] - xy[u]
    tangent = np.divide(
        step,
        lengths[indices, None],
        out=np.zeros_like(step),
        where=lengths[indices, None] > 0,
    )
    return xy[u] + fractions[:, None] * step, tangent, indices, fractions


def _snap(points, tangents, graph, tolerance):
    xy, edges, lengths, _ = graph
    if not len(edges):
        return np.full(len(points), -1), np.zeros(len(points))
    start = xy[edges[:, 0]]
    step = xy[edges[:, 1]] - start
    offset = points[:, None, :] - start
    numerator = np.sum(offset * step, axis=-1)
    fractions = np.clip(
        np.divide(
            numerator,
            lengths**2,
            out=np.zeros_like(numerator),
            where=lengths > 0,
        ),
        0,
        1,
    )
    distances = np.sum((offset - fractions[..., None] * step) ** 2, axis=-1)
    rows = np.arange(len(points))
    nearest = distances.min(axis=1, keepdims=True)
    candidate = (distances <= nearest + 1e-12) & (distances <= tolerance**2)
    unit_steps = np.divide(
        step,
        lengths[:, None],
        out=np.zeros_like(step),
        where=lengths[:, None] > 0,
    )
    heading = np.abs(tangents @ unit_steps.T)
    indices = np.where(candidate, heading, -1).argmax(axis=1)
    return np.where(
        distances[rows, indices] <= tolerance**2, indices, -1
    ), fractions[rows, indices]


def _anchor_paths(graph, indices, fractions):
    _, edges, lengths, vertex_paths = graph
    paths = np.full((len(indices), len(indices)), np.inf)
    valid = np.flatnonzero(indices >= 0)
    if not len(valid):
        return paths
    chosen = indices[valid]
    vertices = edges[chosen]
    f = fractions[valid]
    offsets = np.column_stack((f, 1 - f)) * lengths[chosen, None]
    candidates = np.full((len(valid), len(valid)), np.inf)
    for a in range(2):
        for b in range(2):
            via_vertices = (
                vertex_paths[np.ix_(vertices[:, a], vertices[:, b])]
                + offsets[:, a, None]
                + offsets[None, :, b]
            )
            candidates = np.minimum(candidates, via_vertices)
    on_same_segment = chosen[:, None] == chosen[None, :]
    direct = np.abs(f[:, None] - f[None, :]) * lengths[chosen, None]
    paths[np.ix_(valid, valid)] = np.where(
        on_same_segment, np.minimum(direct, candidates), candidates
    )
    return paths


def _direction(source, target, tolerance):
    points, tangents, indices, fractions = _controls(source)
    matched, snapped = _snap(points, tangents, target, tolerance)
    p, q = np.triu_indices(len(points), k=1)
    source_lengths = _anchor_paths(source, indices, fractions)[p, q]
    target_lengths = _anchor_paths(target, matched, snapped)[p, q]
    source_connected = np.isfinite(source_lengths) & (source_lengths > 1e-8)
    target_connected = np.isfinite(target_lengths) & (target_lengths > 1e-8)
    comparable_disconnected = (
        np.isinf(source_lengths) & (matched[p] >= 0) & (matched[q] >= 0)
    )
    reachable = target_connected[source_connected]
    n_paths = int(source_connected.sum())
    n_disconnected = int(comparable_disconnected.sum())
    n_shortcuts = 0
    similarity = None
    if n_paths:
        length = source_lengths[source_connected]
        mapped = target_lengths[source_connected]
        error = np.ones(n_paths)
        error[reachable] = np.minimum(
            1.0,
            np.abs(length[reachable] - mapped[reachable]) / length[reachable],
        )
        similarity = float(1 - error.mean())
        n_shortcuts = int(
            np.count_nonzero(reachable & (mapped < length - 2 * tolerance))
        )
    return {
        "reachability": float(reachable.mean()) if n_paths else None,
        "path_similarity": similarity,
        "shortcut_rate": n_shortcuts / n_paths if n_paths else None,
        "false_connection_rate": float(
            target_connected[comparable_disconnected].mean()
        )
        if n_disconnected
        else None,
        "path_pairs": n_paths,
        "matched_disconnected_pairs": n_disconnected,
    }


def connectivity_metrics(pred, ref, tolerance=5.0):
    """Return directional fractions and pair counts, with forward from the reference.

    Reachability, path similarity and shortcut rate use all positive-length
    finite source paths. Unsnapped, disconnected and collapsed paths receive
    full path error. A shortcut saves more than twice the snap tolerance.
    False connection rate uses disconnected source pairs with both ends
    snapped. At equally near segments, prefer the source tangent then sorted
    segment geometry. Collinear coincident linework can still be ambiguous.
    Isolated vertices have no linework to evaluate.
    """
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Snap tolerance must be finite and positive")
    proposal, reference = _segments(pred), _segments(ref)
    forward = _direction(reference, proposal, tolerance)
    reverse = _direction(proposal, reference, tolerance)
    a, b = forward["path_similarity"], reverse["path_similarity"]
    if a is None and b is None:
        combined = None
    else:
        combined = 2 * a * b / (a + b) if a and b else 0.0
    return {
        **{f"forward_{key}": value for key, value in forward.items()},
        **{f"reverse_{key}": value for key, value in reverse.items()},
        "bidirectional_path_similarity": combined,
    }
