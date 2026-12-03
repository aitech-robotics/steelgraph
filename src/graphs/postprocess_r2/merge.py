"""Check each grouped support against the central half of the response band."""

import numpy as np
from scipy.ndimage import distance_transform_edt

from .. import spans


def _central_chord(record, metric, points, edges, radius, scale):
    """Bound source-to-chord displacement in each crossed raster cell."""
    a, b = metric[record["end_vertices"]]
    direction = b - a
    length = np.linalg.norm(direction)
    unit = direction / length
    for member in record["members"]:
        source, radii, _ = spans._profile(radius, *points[edges[member]])
        delta = source * scale - a
        along = np.clip(delta @ unit, 0, length)
        distance = np.linalg.norm(delta - along[:, None] * unit, axis=1)
        if np.any(np.maximum(distance[:-1], distance[1:]) > 0.5 * radii):
            return False
    return True


def guarded(graph, probability, xy_scale=(1.0, 1.0)):
    """Keep the original graph and record grouped supports and contact IDs."""
    proposals = spans.project(graph, probability, "supported", xy_scale)
    if all(len(record["members"]) == 1 for record in proposals):
        return proposals
    scale = np.asarray(xy_scale, dtype=float)
    points = np.asarray(graph["vertices"], dtype=float)
    edges = np.asarray(graph["edges"], dtype=int)
    metric = points * scale
    edt = distance_transform_edt(
        np.pad(probability > spans.FOREGROUND, 1), sampling=scale[::-1]
    )[1:-1, 1:-1]
    separate = spans.project(graph, None, "edges")
    grouped = []
    for record in proposals:
        if len(record["members"]) == 1 or _central_chord(
            record, metric, points, edges, edt, scale
        ):
            grouped.append(record)
        else:
            grouped.extend(separate[i] for i in record["members"])
    return sorted(grouped, key=lambda record: record["members"][0])
