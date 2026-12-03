"""Decode centreline maps and apply the fixed R3 refinement."""

from typing import Any

import numpy as np

from .border import extend_border
from .junction import repair_junctions
from .postprocess_r2.merge import guarded
from .rdp8 import raw

R3 = "border_junction_grouped"

State = dict[str, Any]


def _group(
    state: State,
    field: np.ndarray,
    scale: tuple[float, float],
) -> State:
    graph = state["graph"]
    supports = guarded(graph, field, scale)
    edges = graph["edges"]
    if sorted(i for s in supports for i in s["members"]) != list(
        range(len(edges))
    ):
        raise ValueError("Planning supports must partition the corrected graph")
    for support in supports:
        ends = support["end_vertices"]
        vertices = {v for i in support["members"] for v in edges[i]}
        if set(support["contacts"]) != vertices - set(ends):
            raise ValueError("Supports must retain internal contacts")
        if support["vertices"] != [graph["vertices"][v] for v in ends]:
            raise ValueError("Support endpoints must match the corrected graph")
    return state | {"spans": supports}


def _change(
    operation: Any,
    state: State,
    field: np.ndarray,
    scale: tuple[float, float],
) -> State:
    graph, edits = operation(state["graph"], field, scale)
    return {"graph": graph, "edits": [*state.get("edits", ()), *edits]}


def decode(
    probability: np.ndarray, image_wh: tuple[int, int]
) -> dict[str, State]:
    """Decode fixed FP32 maps on the 448-pixel lattice."""
    if len(image_wh) != 2 or any(dim <= 0 for dim in image_wh):
        raise ValueError("Expected positive native image width and height")
    scale = (image_wh[0] / 448, image_wh[1] / 448)
    source = {"graph": raw(probability)}
    border = _change(extend_border, source, probability, scale)
    repaired = _change(repair_junctions, border, probability, scale)
    return {"raw": source, R3: _group(repaired, probability, scale)}
