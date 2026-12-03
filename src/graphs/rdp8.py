"""Fixed RDP8 from the archived graph tracer, with numerical dependencies only."""

import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

TOLERANCES = (3.0, 5.0, 8.0)
THRESHOLD = 0.50
MAX_COMPONENT_SIZE = 31


def compact(vertices, edges):
    unique = sorted(
        {tuple(sorted(map(int, edge))) for edge in edges if edge[0] != edge[1]}
    )
    used = sorted({index for edge in unique for index in edge})
    remap = {index: position for position, index in enumerate(used)}
    return [list(map(float, vertices[index])) for index in used], [
        (remap[a], remap[b]) for a, b in unique
    ]


def component_support(mask, threshold):
    labels, _ = ndi.label(mask > threshold)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return sizes[labels]


def pixel_neighbours(pixels):
    """Match the archived rule suppressing diagonals beside orthogonal links."""
    neighbours = {}
    for y, x in pixels:
        connected = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                target = (y + dy, x + dx)
                if (not (dy or dx)) or target not in pixels:
                    continue
                if (
                    dy
                    and dx
                    and ((y + dy, x) in pixels or (y, x + dx) in pixels)
                ):
                    continue
                connected.append(target)
        neighbours[y, x] = sorted(connected)
    return neighbours


def anchors(skeleton, neighbours):
    special = {point for point, adj in neighbours.items() if len(adj) != 2}
    remaining = set(neighbours)
    while remaining:
        seed = min(remaining)
        stack, component = [seed], []
        remaining.remove(seed)
        while stack:
            point = stack.pop()
            component.append(point)
            for other in neighbours[point]:
                if other in remaining:
                    remaining.remove(other)
                    stack.append(other)
        if any(point in special for point in component):
            continue
        order = [seed]
        previous, current = None, seed
        while True:
            nxt = [
                q for q in neighbours[current] if q != previous and q != seed
            ]
            if not nxt:
                break
            previous, current = current, nxt[0]
            order.append(current)
        special.update(
            order[i] for i in (0, len(order) // 3, 2 * len(order) // 3)
        )

    junctions = np.zeros_like(skeleton, dtype=bool)
    for point in special:
        junctions[point] = len(neighbours[point]) >= 3
    labels, n = ndi.label(junctions, structure=np.ones((3, 3)))
    vertices, node = [], {}
    for key in range(1, n + 1):
        points = np.argwhere(labels == key)
        node.update({tuple(p): len(vertices) for p in points})
        vertices.append(points[:, ::-1].mean(axis=0).tolist())
    for point in sorted(special):
        if point not in node:
            node[point] = len(vertices)
            vertices.append(list(point[::-1]))
    return vertices, node


def chains(neighbours, node):
    visited = set()
    for start, a in sorted(node.items()):
        for second in neighbours[start]:
            link = frozenset((start, second))
            if link in visited:
                continue
            visited.add(link)
            path = [start, second]
            while path[-1] not in node:
                previous, current = path[-2:]
                following = next(
                    p for p in neighbours[current] if p != previous
                )
                visited.add(frozenset((current, following)))
                path.append(following)
            yield a, node[path[-1]], path


def rdp_indices(points, tolerance, mandatory):
    kept = set(mandatory)
    pending = list(zip(mandatory, mandatory[1:]))
    while pending:
        i, j = pending.pop()
        if j - i < 2:
            continue
        rel = points[i + 1 : j] - points[i]
        span = points[j] - points[i]
        squared = span @ span
        if squared > 0:
            projection = np.clip((rel @ span) / squared, 0.0, 1.0)
            rel = rel - projection[:, None] * span
        error = np.einsum("ij,ij->i", rel, rel)
        k = int(error.argmax())
        if error[k] > tolerance * tolerance:
            split = i + 1 + k
            kept.add(split)
            pending.extend(((i, split), (split, j)))
    return sorted(kept)


def trace(skeleton, tolerance):
    """Retain graph incidence and represent curved chains with straight segments."""
    assert tolerance in TOLERANCES, tolerance
    pixels = set(map(tuple, np.argwhere(skeleton)))
    neighbours = pixel_neighbours(pixels)
    vertices, node = anchors(skeleton, neighbours)
    edges = set()
    for a, b, path in chains(neighbours, node):
        if a == b and len(path) < 4:
            continue
        points = np.asarray(path, dtype=float)[:, ::-1].copy()
        points[0], points[-1] = vertices[a], vertices[b]
        mandatory = (0, len(path) - 1)
        if a == b:
            mandatory = (0, len(path) // 3, 2 * len(path) // 3, len(path) - 1)
        indices = rdp_indices(points, tolerance, mandatory)[1:-1]
        if not indices and tuple(sorted((a, b))) in edges:
            indices = [len(path) // 2]
        ids = [a, *range(len(vertices), len(vertices) + len(indices)), b]
        vertices.extend(points[indices].tolist())
        edges.update(tuple(sorted(pair)) for pair in zip(ids, ids[1:]))
    v, e = compact(vertices, edges)
    return {"vertices": v, "edges": [list(pair) for pair in e]}


def raw(
    probability,
    tolerance=8.0,
    *,
    threshold=THRESHOLD,
    cutoff=MAX_COMPONENT_SIZE,
    method="lee",
):
    assert probability.shape == (448, 448) and probability.dtype == np.float32
    assert (
        np.isfinite(probability).all()
        and 0 <= probability.min() <= probability.max() <= 1
    )
    mask = component_support(probability, threshold) > cutoff
    skeleton = skeletonize(mask, method=method).astype(bool)
    return trace(skeleton, tolerance)
