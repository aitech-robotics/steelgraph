"""Project immutable centreline edges to supported collinear planning spans."""

import math
from collections import defaultdict
from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

MODES = ("edges", "degree2", "supported")
TURN_COSINE = math.cos(math.radians(20))
FOREGROUND = 0.50
MEAN_PROBABILITY = 0.60
RESIDUAL_FRACTION_OF_FULL_WIDTH = 0.50


def _knots(a, b):
    """Parametric segment ends and crossings of integer grid lines."""
    cuts = [[0.0, 1.0]]
    for start, end in zip(a, b, strict=True):
        if start != end:
            lo, hi = sorted((start, end))
            cuts.append(
                (np.arange(math.floor(lo) + 1, math.ceil(hi)) - start)
                / (end - start)
            )
    return np.unique(np.concatenate(cuts))


def _profile(field, a, b):
    """Exact minima and average along a piecewise-bilinear raster chord."""
    t = _knots(a, b)
    segment = b - a
    points = a + t[:, None] * segment
    middle = a + ((t[:-1] + t[1:]) / 2)[:, None] * segment
    xy = np.concatenate((points, middle))
    values = map_coordinates(
        field,
        xy[:, ::-1].T,
        order=1,
        mode="constant",
        cval=0.0,
        prefilter=False,
    )
    p, q, m = values[: len(t) - 1], values[1 : len(t)], values[len(t) :]
    quadratic = 2 * (p + q - 2 * m)
    linear = q - p - quadratic
    minimum = np.minimum(p, q)
    u = np.divide(
        -linear, 2 * quadratic, out=np.zeros_like(linear), where=quadratic > 0
    )
    inside = (u > 0) & (u < 1) & (quadratic > 0)
    minimum[inside] = p[inside] + u[inside] * (
        linear[inside] + u[inside] * quadratic[inside]
    )
    mean = float(np.sum(np.diff(t) * ((p + q + 4 * m) / 6)))
    return points, minimum, mean


def project(graph, probability, mode, xy_scale=(1.0, 1.0)):
    """Make an index-preserving edge partition, keeping all graph data untouched.

    `xy_scale` converts pixel-axis steps to a common distance unit, while returned
    endpoints remain in the input grid. Probability may be None in edges mode.
    Contact IDs record junction and degree-two vertices internal to each span.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown planning span mode: {mode}")
    points = np.asarray(graph["vertices"], dtype=float).reshape(-1, 2)
    edges = [tuple(e) for e in graph["edges"]]
    if not np.isfinite(points).all() or any(
        len(e) != 2
        or any(
            not isinstance(v, (int, np.integer)) or not 0 <= v < len(points)
            for v in e
        )
        for e in edges
    ):
        raise ValueError("Invalid centreline graph coordinates or edge indices")

    def record(path, members):
        ends = [int(path[0]), int(path[-1])]
        return dict(
            vertices=points[ends].tolist(),
            members=sorted(members),
            contacts=sorted(set(map(int, path[1:-1]))),
            end_vertices=ends,
        )

    if mode == "edges" or len(edges) < 2:
        return [record(edge, [i]) for i, edge in enumerate(edges)]

    prob = np.asarray(probability, dtype=float)
    scale = np.asarray(xy_scale, dtype=float)
    if (
        prob.ndim != 2
        or min(prob.shape) < 2
        or not np.isfinite(prob).all()
        or prob.min() < 0
        or prob.max() > 1
        or scale.shape != (2,)
        or not np.isfinite(scale).all()
        or np.any(scale <= 0)
    ):
        raise ValueError(
            "Expected a finite 2D probability raster and two positive axis scales"
        )
    # The one-cell background padding accounts for the lattice boundary in EDT.
    edt = distance_transform_edt(
        np.pad(prob > FOREGROUND, 1), sampling=scale[::-1]
    )[1:-1, 1:-1]
    metric = points * scale
    upper = np.asarray(prob.shape[::-1]) - 1
    in_bounds = np.all((points >= 0) & (points <= upper), axis=1)

    @lru_cache(maxsize=None)
    def source_cells(edge):
        a, b = edges[edge]
        xy, radius, _ = _profile(edt, points[a], points[b])
        return xy * scale, 2 * radius

    @lru_cache(maxsize=None)
    def admissible(path, members):
        if not all(in_bounds[v] for v in path):
            return False
        line = metric[list(path)]
        origin, limit = line[0], line[-1]
        chord = limit - origin
        length = np.linalg.norm(chord)
        if not length > 0:
            return False
        tangent = chord / length
        if np.any(np.diff((line - origin) @ tangent) <= 0):
            return False
        for edge in members:
            source, width = source_cells(edge)
            if np.any(width <= 0):
                return False
            delta = source - origin
            foot = np.clip(delta @ tangent, 0, length)
            distance = np.linalg.norm(delta - foot[:, None] * tangent, axis=1)
            # Distance to the finite chord is convex on each source cell.
            # Compare its maximum to the minimum EDT width on that same cell.
            upper_error = np.maximum(distance[:-1], distance[1:])
            if np.any(upper_error > RESIDUAL_FRACTION_OF_FULL_WIDTH * width):
                return False
        _, minimum, mean = _profile(prob, points[path[0]], points[path[-1]])
        return bool(np.all(minimum > FOREGROUND) and mean >= MEAN_PROBABILITY)

    incident = defaultdict(list)
    for i, (a, b) in enumerate(edges):
        if a != b and np.any(points[a] != points[b]):
            incident[a].append(i)
            incident[b].append(i)

    def opposite(edge, vertex):
        a, b = edges[edge]
        return a if b == vertex else b

    links = {}
    for vertex, ports in incident.items():
        if len(ports) < 2 or (mode == "degree2" and len(ports) != 2):
            continue
        candidates = defaultdict(list)
        for i, j in combinations(ports, 2):
            a, b = opposite(i, vertex), opposite(j, vertex)
            u, v = metric[a] - metric[vertex], metric[b] - metric[vertex]
            if u @ v <= -TURN_COSINE * np.linalg.norm(u) * np.linalg.norm(
                v
            ) and admissible((a, vertex, b), (i, j)):
                candidates[i].append(j)
                candidates[j].append(i)
        for i, matches in candidates.items():
            if len(matches) == 1 and candidates[matches[0]] == [i]:
                links[i, vertex] = matches[0]

    def partition(path, members):
        if tuple(points[path[-1]]) < tuple(points[path[0]]):
            path, members = path[::-1], members[::-1]
        n = len(members)
        best = [0] * (n + 1)
        next_stop = [n] * n
        for start in range(n - 1, -1, -1):
            best[start], next_stop[start] = 1 + best[start + 1], start + 1
            for stop in range(n, start + 1, -1):
                count = 1 + best[stop]
                if count <= best[start] and admissible(
                    tuple(path[start : stop + 1]), tuple(members[start:stop])
                ):
                    if count < best[start] or stop > next_stop[start]:
                        best[start], next_stop[start] = count, stop
        start = 0
        while start < n:
            stop = next_stop[start]
            yield record(path[start : stop + 1], members[start:stop])
            start = stop

    result, seen = [], set()
    for i, edge in enumerate(edges):
        free = next((v for v in edge if (i, v) not in links), None)
        if i in seen or free is None:
            continue
        path, members = [free], []
        current = i
        while current is not None:
            assert current not in seen
            members.append(current)
            seen.add(current)
            vertex = opposite(current, path[-1])
            path.append(vertex)
            current = links.get((current, vertex))
        result.extend(partition(path, members))
    # A connected port chain without an exposed end is closed. Retain its edges.
    result.extend(record(e, [i]) for i, e in enumerate(edges) if i not in seen)
    result.sort(key=lambda row: row["members"][0])
    assert sorted(m for r in result for m in r["members"]) == list(
        range(len(edges))
    )
    return result
