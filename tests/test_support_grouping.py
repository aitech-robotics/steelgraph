"""Regression cases for supported span grouping and its radial guard."""

import numpy as np
import pytest

from steelgraph.graphs import spans
from steelgraph.graphs.postprocess_r2.merge import guarded


@pytest.fixture
def tee():
    return {
        "vertices": [[20, 64], [64, 64], [108, 64], [64, 108]],
        "edges": [[0, 1], [1, 2], [1, 3]],
    }


@pytest.fixture
def uniform_support():
    return np.full((128, 128), 0.9)


def test_t_contact_preserves_the_internal_node_and_raster_gap(tee):
    y, x = np.indices((128, 128), dtype=float)
    mask = 0.9 * ((abs(y - 64) <= 4) | ((abs(x - 64) <= 4) & (y >= 64)))
    assert (
        len(spans.project(tee, None, "edges"))
        == len(spans.project(tee, mask, "degree2"))
        == 3
    )
    a, b = spans.project(tee, mask, "supported")
    assert (
        a["members"] == [0, 1] and a["contacts"] == [1] and b["members"] == [2]
    )
    mask[:, 80:82] = 0
    assert len(spans.project(tee, mask, "supported")) == 3


def test_span_profile_captures_bilinear_extrema():
    assert np.isclose(
        spans._profile(
            np.array([[1.0, 0.0], [0.0, 1.0]]),
            np.array([0.0, 0.0]),
            np.array([1.0, 1.0]),
        )[1][0],
        0.5,
    )


def test_x_contact_groups_opposite_arms(tee, uniform_support):
    crossing = {
        "vertices": [*tee["vertices"], [64, 20]],
        "edges": [*tee["edges"], [1, 4]],
    }
    assert [
        r["members"]
        for r in spans.project(crossing, uniform_support, "supported")
    ] == [[0, 1], [2, 3]]


def test_ambiguous_collinear_candidates_remain_separate(tee, uniform_support):
    ambiguous = {
        "vertices": [*tee["vertices"], [109, 65]],
        "edges": [*tee["edges"], [1, 4]],
    }
    assert len(spans.project(ambiguous, uniform_support, "supported")) == 4


def test_disconnected_coincident_vertices_remain_separate(tee, uniform_support):
    detached = {
        "vertices": [*tee["vertices"], [64, 64]],
        "edges": [[0, 1], [4, 2], [1, 3]],
    }
    assert len(spans.project(detached, uniform_support, "supported")) == 3


def test_accumulated_curvature_splits_a_chain():
    y, x = np.indices((128, 128), dtype=float)
    curve = {
        "vertices": [[10, 58], [40, 55], [70, 55], [100, 58]],
        "edges": [[0, 1], [1, 2], [2, 3]],
    }
    raster = np.stack((x, y), axis=-1)
    support = np.zeros(x.shape, dtype=bool)
    for i, j in curve["edges"]:
        a, b = np.asarray(curve["vertices"])[[i, j]]
        t = np.clip(((raster - a) @ (b - a)) / np.sum((b - a) ** 2), 0, 1)
        support |= (
            np.linalg.norm(raster - a - t[..., None] * (b - a), axis=-1) <= 2
        )
    rows = spans.project(curve, 0.9 * support, "supported")
    assert sorted(len(r["members"]) for r in rows) == [1, 2]


def test_closed_loop_preserves_its_segments(uniform_support):
    theta = np.arange(24) * 2 * np.pi / 24
    loop = {
        "vertices": np.column_stack(
            (64 + 25 * np.cos(theta), 64 + 25 * np.sin(theta))
        ).tolist(),
        "edges": [[i, (i + 1) % 24] for i in range(24)],
    }
    assert len(spans.project(loop, uniform_support, "supported")) == 24


def test_degree_two_grouping_respects_axis_scaling(uniform_support):
    bend = {
        "vertices": [[10, 50], [50, 50], [90, 61]],
        "edges": [[0, 1], [1, 2]],
    }
    original = spans.project(bend, uniform_support, "degree2")
    assert len(original) == 1
    assert (
        len(spans.project(bend, uniform_support, "degree2", xy_scale=(0.5, 1)))
        == 2
    )
    assert (
        spans.project(bend, uniform_support, "degree2", xy_scale=(3, 3))
        == original
    )


def test_radial_guard_preserves_t_contact_under_uniform_scaling():
    y, x = np.indices((100, 100))
    tee = {
        "vertices": [[12, 40], [50, 40], [88, 40], [50, 75]],
        "edges": [[0, 1], [1, 2], [1, 3]],
    }
    probability = 0.9 * ((abs(y - 40) <= 4) | (abs(x - 50) <= 4))
    result = guarded(tee, probability)
    assert [record["members"] for record in result] == [[0, 1], [2]]
    assert result[0]["contacts"] == [1]
    assert result == guarded(tee, probability, (2.0, 2.0))


def test_radial_guard_rejects_an_off_centre_chord():
    y, _ = np.indices((100, 100))
    bend = {
        "vertices": [[12, 40], [32, 43], [88, 40]],
        "edges": [[0, 1], [1, 2]],
    }
    band = 0.9 * (abs(y - 41) <= 5)
    assert len(spans.project(bend, band, "supported")) == 1
    assert len(guarded(bend, band)) == 2
