"""Detector geometry, paths, masks and physically observed interpolation support."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .contracts import array_of, number, position, require


@dataclass(frozen=True)
class NativePath:
    points: np.ndarray
    physical_pitch: float
    coordinate_source: str
    closed: bool

    @property
    def arcs(self):
        prior = np.roll(self.points, 1, axis=0) if self.closed else self.points[:-1]
        later = self.points if self.closed else self.points[1:]
        return np.linalg.norm(later - prior, axis=1)

    @property
    def length_px(self):
        return float(self.arcs.sum())

    @property
    def length_um(self):
        return float(self.length_px * self.physical_pitch)

    @property
    def signed_double_area(self):
        x, y = self.points.T
        return -float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

    def public(self):
        return {'sample_coordinates_xy': self.points.tolist(), 'closed': self.closed,
                'path_source': self.coordinate_source, 'sampling_count': len(self.points),
                'perimeter_um': self.length_um, 'area_um2': abs(self.signed_double_area) * self.physical_pitch ** 2 / 2,
                'winding_orientation': 'counterclockwise' if self.signed_double_area > 0 else 'clockwise'}


def orientation(a, b, c):
    ab = b - a
    ac = c - a
    return ab[0] * ac[1] - ab[1] * ac[0]


def touches(a, b, point, tolerance=1e-10):
    return (abs(orientation(a, b, point)) <= tolerance and
            np.all(point >= np.minimum(a, b) - tolerance) and
            np.all(point <= np.maximum(a, b) + tolerance))


def edge_intersection(a, b, c, d, tolerance=1e-10):
    abc = orientation(a, b, c)
    abd = orientation(a, b, d)
    cda = orientation(c, d, a)
    cdb = orientation(c, d, b)
    # Strict crossing, or an endpoint touches either finite segment.
    if abc * abd < -tolerance and cda * cdb < -tolerance:
        return True
    return touches(a, b, c) or touches(a, b, d) or touches(c, d, a) or touches(c, d, b)


def simple_polygon(vertices):
    length = len(vertices)
    for start in range(length):
        a, b = vertices[start], vertices[(start + 1) % length]
        if np.linalg.norm(b - a) < 1e-9:
            return False
        for other in range(start + 2, length):
            if start == 0 and other == length - 1:
                continue
            c, d = vertices[other], vertices[(other + 1) % length]
            if edge_intersection(a, b, c, d):
                return False
    return True


def checked_vertices(raw, shape, low=3, high=48):
    rows, columns = shape
    points = np.asarray([position(item, columns, rows, 'Path vertex') for item in array_of(raw, 'Path vertices', low, high)])
    require(np.linalg.norm(points[0] - points[-1]) > 1e-8,
            'Provide the plan vertices without repeating the closing corner.')
    if low >= 3:
        require(simple_polygon(points), 'A winding contour must be a simple shape without crossing or touching itself.')
    return points


def circle(centre, radius, samples, shape, pitch):
    rows, columns = shape
    x, y = position(centre, columns, rows, 'Contour center')
    distance = number(radius, 'Contour radius in native pixels', 2, min(rows, columns) / 2)
    require(min(x, y, columns - 1 - x, rows - 1 - y) >= distance,
            'The whole closed contour must lie inside the original detector.')
    angles = np.linspace(-np.pi, np.pi, samples, endpoint=False)
    points = np.stack((x + distance * np.cos(angles), y - distance * np.sin(angles)), axis=1)
    return NativePath(points, pitch, 'original circular contour', True)


def resample_polyline(vertices, spacing, closed, maximum=4096):
    sample_count = 0
    parts = []
    points = np.roll(vertices, -1, axis=0) if closed else vertices[1:]
    for a, b in zip(vertices, points):
        length = float(np.linalg.norm(b - a))
        edges = max(1, math.ceil(length / spacing))
        sample_count += edges
        require(sample_count <= maximum, 'Choose fewer original path points or a larger spacing.', 413)
        parts.extend(a + (b - a) * t for t in np.arange(edges) / edges)
    if not closed:
        parts.append(vertices[-1])
    return np.stack(parts)


def polygon(raw, shape, pitch, spacing, *, closed=True):
    vertices = checked_vertices(raw, shape, 3 if closed else 2)
    require(not any(np.linalg.norm(a - b) <= 1e-8 for a, b in zip(vertices, vertices[1:])),
            'Consecutive path vertices must be different.')
    result = NativePath(resample_polyline(vertices, spacing, closed), pitch,
                        'operator-traced original polygon' if closed else 'operator-traced original section', closed)
    if closed:
        require(abs(result.signed_double_area) > .75, 'The supported contour needs an enclosed interior.')
    return result


def nearest_coordinates(points, shape):
    rounded = np.rint(points).astype(int)
    xs, ys = rounded.T
    require(np.all((xs >= 0) & (ys >= 0) & (xs < shape[1]) & (ys < shape[0])),
            'Some path points are outside the native detector.')
    return ys, xs


def dependency_grid(points, shape):
    xs, ys = points.T
    left = np.floor(xs).astype(int)
    top = np.floor(ys).astype(int)
    right = left + 1
    bottom = top + 1
    delta_x = xs - left
    delta_y = ys - top
    neighbors = np.stack((np.column_stack((left, top)), np.column_stack((right, top)),
                          np.column_stack((left, bottom)), np.column_stack((right, bottom))), axis=1)
    weights = np.stack(((1 - delta_x) * (1 - delta_y), delta_x * (1 - delta_y),
                        (1 - delta_x) * delta_y, delta_x * delta_y), axis=1)
    within = ((neighbors[:, :, 0] >= 0) & (neighbors[:, :, 0] < shape[1]) &
              (neighbors[:, :, 1] >= 0) & (neighbors[:, :, 1] < shape[0]))
    checked = np.array(neighbors)
    checked[:, :, 0] = np.clip(checked[:, :, 0], 0, shape[1] - 1)
    checked[:, :, 1] = np.clip(checked[:, :, 1], 0, shape[0] - 1)
    return neighbors, checked, weights, within


def weighted_sample(array, support, points):
    neighbors, checked, weights, within = dependency_grid(points, array.shape)
    observed = array[checked[:, :, 1], checked[:, :, 0]]
    accepted = np.all((weights < 1e-10) | (within & support[checked[:, :, 1], checked[:, :, 0]]), axis=1)
    result = np.sum(np.where(weights > 1e-10, np.where(np.isfinite(observed), observed, 0) * weights, 0), axis=1)
    result[~accepted] = np.nan
    return result, accepted, neighbors, weights


def point_mask(raw, shape):
    corners = checked_vertices(raw, shape)
    rows, columns = shape
    yy, xx = np.indices(shape)
    inside = np.zeros(shape, dtype=bool)
    boundary = np.zeros(shape, dtype=bool)
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        rise = b[1] - a[1]
        run = b[0] - a[0]
        line = (xx - a[0]) * rise - (yy - a[1]) * run
        touch = (np.abs(line) < 1e-8) & (xx >= min(a[0], b[0])) & (xx <= max(a[0], b[0]))
        touch &= (yy >= min(a[1], b[1])) & (yy <= max(a[1], b[1]))
        boundary |= touch
        if rise != 0:
            passing = (a[1] > yy) != (b[1] > yy)
            at_x = a[0] + (yy - a[1]) * run / rise
            inside ^= passing & (xx < at_x)
    return inside | boundary, corners


def circular_error(result, target, period):
    return np.abs((result - target + period / 2) % period - period / 2)


def longest_run(flags, closed=False):
    flags = np.asarray(flags, dtype=bool)
    if not flags.any():
        return 0
    if flags.all():
        return len(flags)
    doubled = np.r_[flags, flags] if closed else flags
    wrapped = np.r_[False, doubled, False]
    changes = np.flatnonzero(wrapped[1:] != wrapped[:-1])
    return min(len(flags), int(np.max(changes[1::2] - changes[::2])))


def contiguous_segments(flags, closed=False):
    flags = np.asarray(flags, dtype=bool)
    windows = []
    initial = np.r_[False, flags, False]
    edges = np.flatnonzero(initial[1:] != initial[:-1])
    for start, stop in zip(edges[::2], edges[1::2]):
        windows.append({'start': int(start), 'count': int(stop - start), 'wraps': False})
    if closed and len(windows) > 1 and flags[0] and flags[-1]:
        final = windows.pop(-1)
        first = windows.pop(0)
        windows.append({'start': final['start'], 'count': final['count'] + first['count'], 'wraps': True})
    return sorted(windows, key=lambda row: row['start'])
