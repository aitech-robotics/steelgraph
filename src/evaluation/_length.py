"""Buffered graph-length agreement on the evaluation lattice."""

import numpy as np
import shapely

GRAPH_TOLERANCE_PX = 5.0


def geometry(graph):
    xy = np.asarray(graph["vertices"], dtype=float).reshape(-1, 2)
    edges = np.asarray(graph["edges"], dtype=int).reshape(-1, 2)
    xy = xy[edges]
    segments = shapely.linestrings(xy[np.any(xy[:, 0] != xy[:, 1], axis=1)])
    return shapely.union_all(segments), segments


def buffered_fraction(source, targets, radius):
    # Union polygons first. Separately clipped line segments may differ by
    # floating-point noise and then double-count nominally coincident length.
    tubes = shapely.buffer(targets, radius, quad_segs=32)
    overlap = shapely.intersection(source, shapely.union_all(tubes))
    return float(np.clip(overlap.length / source.length, 0, 1))


def scores(pred, ref, radius):
    pred_line, pred_segments = pred
    ref_line, ref_segments = ref
    if ref_line.length == 0:
        return None, None, None
    if pred_line.length == 0:
        return 0.0, 0.0, 0.0
    precision = buffered_fraction(pred_line, ref_segments, radius)
    recall = buffered_fraction(ref_line, pred_segments, radius)
    harmonic = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return precision, recall, harmonic


def graph_scores(graph, reference_geometry):
    return scores(geometry(graph), reference_geometry, GRAPH_TOLERANCE_PX)


def support_scores(spans, reference_geometry):
    vertices = [point for span in spans for point in span["vertices"]]
    graph = {
        "vertices": vertices,
        "edges": [[i, i + 1] for i in range(0, len(vertices), 2)],
    }
    return graph_scores(graph, reference_geometry)
