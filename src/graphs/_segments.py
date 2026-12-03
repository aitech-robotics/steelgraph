"""Shared planar segment predicates for centreline repair."""

import numpy as np


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def intersects(a, b, c, d, eps):
    if np.any(
        np.maximum(np.minimum(a, b), np.minimum(c, d))
        > np.minimum(np.maximum(a, b), np.maximum(c, d)) + eps
    ):
        return False
    u, v = b - a, d - c
    x1, x2 = cross(u, c - a), cross(u, d - a)
    y1, y2 = cross(v, a - c), cross(v, b - c)
    ut, vt = eps * np.linalg.norm(u), eps * np.linalg.norm(v)
    return (
        min(x1, x2) <= ut
        and max(x1, x2) >= -ut
        and min(y1, y2) <= vt
        and max(y1, y2) >= -vt
    )
