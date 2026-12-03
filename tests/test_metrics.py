"""Small synthetic fixtures for the public numerical methods."""

import numpy as np

from steelgraph.evaluation.graph_metrics import score_state
from steelgraph.graphs import decode


def test_graph_decoders_and_r3():
    line = np.zeros((448, 448), dtype=np.float32)
    line[30:33, 35:65] = 0.9
    states = decode(line, (448, 448))
    raw = states["raw"]["graph"]
    assert len(raw["edges"]) == 1
    corrected = states["border_junction_grouped"]
    assert corrected["spans"][0]["members"] == [0]
    values = score_state(corrected, {"graph": raw, "dimensions": [448, 448]})
    for metric in (
        "node_precision",
        "edge_f1_15",
        "apls_recall_30",
        "path_similarity",
        "length_f1",
        "support_f1",
    ):
        assert values[metric] == 1.0
    assert values["exact_graph_5"]
