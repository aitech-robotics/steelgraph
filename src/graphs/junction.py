"""Local junction hypotheses from the sealed centreline probability map."""

from collections import defaultdict
from itertools import combinations

import numpy as np

from ._segments import cross, intersects
from .postprocess_r2 import gap


def _adjacency(edges):
    incident = defaultdict(list)
    for index, (a, b) in enumerate(edges):
        incident[a].append((index, b))
        incident[b].append((index, a))
    return incident


def _profile(field, a, b, scale):
    t = np.linspace(0.0, 1.0, gap.CHORD_SAMPLES)[:, None]
    evidence = gap._sample(field, (1.0 - t) * a + t * b, scale)
    above = evidence >= gap.FOREGROUND
    supported = above[:-1] & above[1:]
    delimiters = np.flatnonzero(np.r_[True, supported, True])
    run = np.diff(delimiters).max() - 1
    dropout = np.linalg.norm(b - a) * run / len(supported)
    mean = (evidence.sum() - 0.5 * (evidence[0] + evidence[-1])) / len(
        supported
    )
    return float(supported.mean()), float(mean), float(dropout)


def _continuations(points, edges, probability, edt, scale, eps):
    """Propose T contacts bounded by the continuing member's own width."""
    index = np.asarray(edges, dtype=int)
    starts, ends = points[index[:, 0]], points[index[:, 1]]
    deltas = ends - starts
    lengths = np.linalg.norm(deltas, axis=1)
    proposals = []
    for vertex, attached in sorted(_adjacency(edges).items()):
        if len(attached) != 1:
            continue
        source, neighbour = attached[0]
        if lengths[source] <= eps:
            continue
        start = points[vertex]
        tangent = (start - points[neighbour]) / lengths[source]
        crossing = gap._first_crossing(
            start,
            tangent,
            starts,
            deltas,
            lengths,
            source,
            eps,
        )
        if crossing is None:
            continue
        host, distance, fraction = crossing
        if lengths[source] < gap.MIN_SOURCE_TO_EXTENSION * distance:
            continue
        end = start + distance * tangent
        source_radius = gap._probe_radius(
            edt,
            start,
            -tangent,
            min(lengths[source] / 3.0, 2.0 * distance),
            scale,
        )
        if (
            source_radius <= eps
            or distance > gap.MAX_EXTENSION_RADII * source_radius
        ):
            continue
        host_tangent = deltas[host] / lengths[host]
        left, right = lengths[host] * np.array([fraction, 1.0 - fraction])
        host_radius = min(
            gap._probe_radius(
                edt, end, -host_tangent, min(left, 2.0 * distance), scale
            ),
            gap._probe_radius(
                edt, end, host_tangent, min(right, 2.0 * distance), scale
            ),
        )
        if host_radius <= eps or min(left, right) < host_radius:
            continue
        covered, mean, dropout = _profile(probability, start, end, scale)
        if (
            covered < gap.MIN_CHORD_COVERAGE
            or mean < gap.MIN_CHORD_MEAN
            or dropout > 2.0 * source_radius
        ):
            continue
        candidate = gap._Proposal(
            vertex,
            source,
            host,
            start.copy(),
            end,
            fraction,
            distance,
            source_radius,
            covered,
            mean,
        )
        proposals.append((candidate, host_radius, dropout))
    rejected = {
        x.vertex
        for a, b in combinations(proposals, 2)
        if gap._conflicts(a[0], b[0], eps)
        for x in (a[0], b[0])
    }
    return [
        proposal for proposal in proposals if proposal[0].vertex not in rejected
    ]


def _extend(points, edges, probability, edt, scale, eps):
    splits, records = defaultdict(list), []
    for edit, host_radius, dropout in _continuations(
        points, edges, probability, edt, scale, eps
    ):
        points[edit.vertex] = edit.end
        splits[edit.host].append((edit.fraction, edit.vertex))
        records.append(
            {
                "kind": "T_continuation",
                "vertex": edit.vertex,
                "start": (edit.start / scale).tolist(),
                "end": (edit.end / scale).tolist(),
                "host_edge": edit.host,
                "source_edge": edit.source,
                "gap_length": edit.distance,
                "source_radius": edit.radius,
                "host_radius": host_radius,
                "unsupported_run": dropout,
                "support_fraction": edit.coverage,
                "mean_probability": edit.mean_probability,
            }
        )
    result = []
    for index, (a, b) in enumerate(edges):
        if index not in splits:
            result.append((a, b))
            continue
        chain = [a, *(v for _, v in sorted(splits[index])), b]
        result.extend(zip(chain, chain[1:]))
    return result, records


def _line_crossing(points, neighbours, eps):
    """Find a pairing of four distinct arms crossing inside both chords."""
    a, *rest = points[neighbours]
    for i, b in enumerate(rest):
        c, d = [p for j, p in enumerate(rest) if j != i]
        u, v = b - a, d - c
        length_u, length_v = np.linalg.norm(u), np.linalg.norm(v)
        det = cross(u, v)
        if (
            min(length_u, length_v) <= eps
            or abs(det) < gap.MIN_TRANSVERSE_SINE * length_u * length_v
        ):
            continue
        s, t = cross(c - a, v) / det, cross(c - a, u) / det
        if 0.0 < s < 1.0 and 0.0 < t < 1.0:
            yield a + s * u


def _new_conflict(point, points, edges, a, b, arms, eps):
    for old, neighbour in arms:
        anchor = points[neighbour]
        for v, w in edges:
            if {v, w} & {a, b, neighbour}:
                continue
            c, d = points[v], points[w]
            if intersects(point, anchor, c, d, eps) and not intersects(
                points[old],
                anchor,
                c,
                d,
                eps,
            ):
                return True
    return False


def _crossing_position(points, edges, a, b, arms, probability, edt, scale, eps):
    """Consolidate a short connector if four supported arms fit one crossing."""
    coordinates = points[[a, b]]
    radii = gap._sample(edt, coordinates, scale)
    if (
        min(radii) <= eps
        or np.linalg.norm(coordinates[0] - coordinates[1]) > radii.sum()
    ):
        return None
    fits = list(_line_crossing(points, [end for _, end in arms], eps))
    if len(fits) != 1:
        return None
    (fitted,) = fits
    (fitted_radius,) = gap._sample(edt, fitted[None, :], scale)
    if fitted_radius <= eps or np.any(
        np.linalg.norm(fitted - coordinates, axis=1) > radii + fitted_radius,
    ):
        return None
    old_profiles = [
        _profile(probability, points[end], points[old], scale)
        for old, end in arms
    ]
    positions = np.vstack(
        [
            coordinates,
            fitted,
            coordinates.mean(axis=0),
            (coordinates + fitted) / 2.0,
        ]
    )
    candidates = []
    for point in positions:
        (radius,) = gap._sample(edt, point[None, :], scale)
        if radius <= eps:
            continue
        profiles = [
            _profile(probability, points[end], point, scale) for _, end in arms
        ]
        # Permit redistribution only inside one shared ridge radius per arm.
        if any(
            new[0] < gap.MIN_CHORD_COVERAGE
            or new[1] < gap.MIN_CHORD_MEAN
            or new[2] > prev[2] + radius
            or (prev[0] - new[0]) * np.linalg.norm(points[end] - point) > radius
            for (_, end), new, prev in zip(arms, profiles, old_profiles)
        ) or _new_conflict(point, points, edges, a, b, arms, eps):
            continue
        score = (
            min(new[0] for new in profiles),
            min(new[1] for new in profiles),
            -np.linalg.norm(point - fitted),
        )
        candidates.append((score, point))
    return (
        max(candidates, key=lambda entry: entry[0])[1] if candidates else None
    )


def _consolidate(points, edges, probability, edt, scale, eps):
    incident = _adjacency(edges)
    if not incident:
        return points, edges, []
    edits = []
    for a, b in edges:
        if len(incident[a]) != 3 or len(incident[b]) != 3:
            continue
        arms = [
            (v, w) for v in (a, b) for _, w in incident[v] if w not in (a, b)
        ]
        vertices = {a, b, *(end for _, end in arms)}
        if len(vertices) != 6:
            continue
        pos = _crossing_position(
            points, edges, a, b, arms, probability, edt, scale, eps
        )
        if pos is not None:
            edits.append((a, b, pos.copy(), vertices))
    disputed = {
        (item[0], item[1])
        for first, second in combinations(edits, 2)
        if first[3] & second[3]
        for item in (first, second)
    }
    replacement, records = {}, []
    for a, b, point, _ in edits:
        if (a, b) in disputed:
            continue
        records.append(
            {
                "kind": "X_consolidation",
                "vertices": [a, b],
                "start": (points[b] / scale).tolist(),
                "other_start": (points[a] / scale).tolist(),
                "end": (point / scale).tolist(),
            }
        )
        replacement[b] = a
        points[a] = point
    retained = [i for i in range(len(points)) if i not in replacement]
    renumber = {v: i for i, v in enumerate(retained)}
    remapped = [
        (replacement.get(a, a), replacement.get(b, b)) for a, b in edges
    ]
    final_edges = [(renumber[a], renumber[b]) for a, b in remapped if a != b]
    return points[retained], final_edges, records


def repair_junctions(
    graph,
    probability,
    xy_scale=(1.0, 1.0),
    *,
    continuations=True,
    crossings=True,
):
    """Return a separately testable junction variant and its edit records.

    The probability field is the model's centreline head. Widths measured
    from it describe image evidence, rather than the material or tool width.
    """
    points = np.asarray(graph["vertices"], dtype=float).reshape(-1, 2)
    edges = [tuple(map(int, edge)) for edge in graph["edges"]]
    prob = np.asarray(probability)
    scale = np.asarray(xy_scale, dtype=float)
    if not edges or not (continuations or crossings):
        return graph, []
    if (
        prob.ndim != 2
        or scale.shape != (2,)
        or np.any(scale <= 0)
        or not np.isfinite(scale).all()
    ):
        raise ValueError("Expected a centreline map and positive XY scale")
    upper = np.asarray(prob.shape[::-1]) - 1
    if np.any((points < 0) | (points > upper)):
        return graph, []
    eps = gap.RELATIVE_EPSILON * np.linalg.norm(upper * scale)
    points = points * scale
    edt = gap.distance_transform_edt(
        np.pad(prob >= gap.FOREGROUND, 1), sampling=scale[::-1]
    )[1:-1, 1:-1]
    edits = []
    if continuations and len(edges) > 1:
        edges, edits = _extend(points, edges, prob, edt, scale, eps)
    if crossings:
        points, edges, crossing_edits = _consolidate(
            points,
            edges,
            prob,
            edt,
            scale,
            eps,
        )
        edits.extend(crossing_edits)
    if not edits:
        return graph, []
    return {
        "vertices": (points / scale).tolist(),
        "edges": [list(e) for e in edges],
    }, edits
