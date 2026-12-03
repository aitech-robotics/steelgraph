"""Extend an observed terminal centreline only to a supported image boundary."""

from collections import defaultdict

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates

from ._segments import intersects

FOREGROUND = 0.50
MAX_EXTENSION_RADII = 4.0
MIN_SOURCE_TO_EXTENSION = 1.50
RELATIVE_EPSILON = 64 * np.finfo(float).eps


def _sample(field, points, scale):
    pixels = np.clip(points / scale, 0, np.array(field.shape[::-1]) - 1)
    return map_coordinates(
        field, pixels[:, ::-1].T, order=1, mode="nearest", prefilter=False
    )


def _propose(vertex, source_edge, point, other, upper, scale, prob, edt, eps):
    length = np.linalg.norm(point - other)
    if length <= eps or np.any((point <= eps) | (upper - point <= eps)):
        return None
    tangent = (point - other) / length
    face = np.where(tangent > 0, upper, 0.0)
    distances = np.full(2, np.inf)
    np.divide(face - point, tangent, out=distances, where=tangent != 0)
    axis = int(np.argmin(distances))
    distance = float(distances[axis])
    if distance <= eps or MIN_SOURCE_TO_EXTENSION * distance > length:
        return None
    end = point + distance * tangent
    end[axis] = face[axis]

    # Measure support inward so frame truncation does not define its width.
    inward = np.linspace(0, min(length / 3, 2 * distance), 9)
    samples = _sample(edt, point - inward[:, None] * tangent, scale)
    radius = float(np.median(samples))
    if distance > MAX_EXTENSION_RADII * radius:
        return None

    # Probe at least every half map pixel, including the boundary sample.
    steps = int(np.ceil(2 * np.linalg.norm((end - point) / scale)))
    chord = np.linspace(point, end, steps + 1)
    confidence = float(_sample(prob, chord, scale).min())
    if confidence < FOREGROUND:
        return None
    return {
        "vertex": vertex,
        "source_edge": source_edge,
        "start": (point / scale).tolist(),
        "end": (end / scale).tolist(),
        "distance": distance,
        "local_radius": radius,
        "min_probability": confidence,
        "kind": "fov",
    }


def extend_border(graph, probability, xy_scale=(1.0, 1.0)):
    """Return a graph and an edit ledger of censored field-of-view endpoints.

    Each degree-one endpoint follows its straight incident edge to the image
    boundary when the complete extra chord is supported by the centreline map.
    Edits preserve edge and vertex identities and never imply a physical end.
    The boundary is the last observable pixel centre on its side of the map.
    """
    points = np.array(graph["vertices"], dtype=float).reshape(-1, 2)
    edges = [list(edge) for edge in graph["edges"]]
    if not np.isfinite(points).all() or any(
        len(edge) != 2
        or any(
            not isinstance(vertex, (int, np.integer))
            or not 0 <= vertex < len(points)
            for vertex in edge
        )
        for edge in edges
    ):
        raise ValueError("Expected finite points and valid vertex indices")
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
            "Expected a bounded probability map and positive XY scale"
        )

    unchanged = {"vertices": points.tolist(), "edges": edges}
    upper = np.array(prob.shape[::-1]) - 1
    if not edges or np.any((points < 0) | (points > upper)):
        return unchanged, []
    physical = points * scale
    upper = upper * scale
    eps = RELATIVE_EPSILON * np.linalg.norm(upper)
    edt = distance_transform_edt(
        np.pad(prob >= FOREGROUND, 1), sampling=scale[::-1]
    )[1:-1, 1:-1]
    incident = defaultdict(list)
    for index, (a, b) in enumerate(edges):
        incident[a].append((index, b))
        incident[b].append((index, a))

    candidates = []
    for vertex, links in sorted(incident.items()):
        if len(links) != 1:
            continue
        source, other = links[0]
        record = _propose(
            vertex,
            source,
            physical[vertex],
            physical[other],
            upper,
            scale,
            prob,
            edt,
            eps,
        )
        if record is None:
            continue
        begin, end = physical[vertex], np.asarray(record["end"]) * scale
        if any(
            intersects(begin, end, physical[a], physical[b], eps)
            for index, (a, b) in enumerate(edges)
            if index != source
        ):
            continue
        candidates.append((begin, end, record))

    edits = []
    for index, (begin, end, record) in enumerate(candidates):
        if any(
            intersects(begin, end, a, b, eps)
            for other, (a, b, _) in enumerate(candidates)
            if other != index
        ):
            continue
        unchanged["vertices"][record["vertex"]] = record["end"]
        edits.append(record)
    return unchanged, edits
