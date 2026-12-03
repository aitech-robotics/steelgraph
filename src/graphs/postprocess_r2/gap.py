"""Geometric tests used to recover supported T contacts."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt as distance_transform_edt
from scipy.ndimage import map_coordinates

from .._segments import cross, intersects

FOREGROUND = 0.50
MIN_TRANSVERSE_SINE = 0.50  # 30 degrees from either parallel direction.
MAX_EXTENSION_RADII = 4.0
MIN_CHORD_COVERAGE = 0.50
MIN_CHORD_MEAN = 0.45
MIN_SOURCE_TO_EXTENSION = 1.50
PROBE_SAMPLES = 9
CHORD_SAMPLES = 65
RELATIVE_EPSILON = 64 * np.finfo(float).eps


@dataclass(frozen=True)
class _Proposal:
    vertex: int
    source: int
    host: int
    start: np.ndarray
    end: np.ndarray
    fraction: float
    distance: float
    radius: float
    coverage: float
    mean_probability: float


def _sample(field, p, scale):
    return map_coordinates(
        field,
        (p / scale)[:, ::-1].T,
        order=1,
        mode="constant",
        cval=0.0,
        prefilter=False,
    )


def _first_crossing(point, direction, starts, deltas, lengths, source, eps):
    offset = starts - point
    denominator = cross(direction, deltas)
    crosses = np.abs(denominator) > RELATIVE_EPSILON * lengths
    # An overlapping foreign collinear segment obstructs the ray as well.
    # Its fraction stays NaN, making it ineligible as a host.
    longitudinal_start = offset @ direction
    longitudinal_end = longitudinal_start + deltas @ direction
    collinear = (np.abs(cross(offset, direction)) <= eps) & (
        np.maximum(longitudinal_start, longitudinal_end) >= -eps
    )
    distance = np.where(
        collinear,
        np.maximum(np.minimum(longitudinal_start, longitudinal_end), 0),
        np.inf,
    )
    fractions = np.full(len(lengths), np.nan)
    fractions[crosses] = (
        cross(offset[crosses], direction) / denominator[crosses]
    )
    distance[crosses] = (
        cross(offset[crosses], deltas[crosses]) / denominator[crosses]
    )
    outside = (fractions < -RELATIVE_EPSILON) | (
        fractions > 1 + RELATIVE_EPSILON
    )
    distance[outside | (distance < -eps) | (lengths <= eps)] = np.inf
    distance[source] = np.inf
    index = int(np.argmin(distance))
    first = float(distance[index])
    if not np.isfinite(first) or first <= eps:
        return None
    if np.count_nonzero(distance <= first + eps) != 1:
        return None
    if not (0.0 < fractions[index] < 1.0):
        return None
    if abs(denominator[index]) < MIN_TRANSVERSE_SINE * lengths[index]:
        return None
    return index, first, float(fractions[index])


def _probe_radius(edt, point, direction, length, scale):
    distances = np.linspace(0.0, length, PROBE_SAMPLES)
    samples = _sample(edt, point + distances[:, None] * direction, scale)
    # A single bright blob at the contact cannot establish support on a flank.
    return float(np.median(samples)) if np.count_nonzero(samples) >= 7 else 0.0


def _conflicts(a, b, eps):
    return (
        a.source == b.host
        or b.source == a.host
        or (
            a.host == b.host
            and np.linalg.norm(a.end - b.end) <= max(a.radius, b.radius)
        )
        or intersects(a.start, a.end, b.start, b.end, eps)
    )
