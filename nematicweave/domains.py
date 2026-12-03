"""Region texture, boundary alignment, and native director wall evidence."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .contracts import (array_of, box, optional_integer, optional_number,
                        require)
from .geometry import circular_error, contiguous_segments, point_mask, polygon
from .polarimetry import numerical, quantiles
from .topology import path_samples


@dataclass(frozen=True)
class RegionalOrder:
    supported_count: int
    requested_count: int
    mean_axis_rad: float | None
    coherence: float | None
    uncertainty_rad: float | None
    weighted_optical_amplitude: float | None
    angles: np.ndarray
    weights: np.ndarray
    physically_distinct_group_count: int

    def public(self, harmonic):
        return {'native_supported_pixels': self.supported_count, 'selected_pixels': self.requested_count,
                'usable_fraction': None if self.requested_count == 0 else self.supported_count / self.requested_count,
                'mean_axis_in_principal_equivalence_degrees': None if self.mean_axis_rad is None else float(np.rad2deg(self.mean_axis_rad)),
                'circular_coherence': self.coherence,
                'mean_axis_noise_bound_degrees': None if self.uncertainty_rad is None else float(np.rad2deg(self.uncertainty_rad)),
                'weighted_mean_modulation_fraction': self.weighted_optical_amplitude,
                'axis_period_degrees': 180 / harmonic, 'reliable_connected_coverage': self.physically_distinct_group_count}


def region_support(field, controls):
    shape = field.acquisition.shape
    height, width = shape
    vertices = controls.get('vertices_xy')
    if vertices is not None:
        take, actual = point_mask(vertices, shape)
        return take, {'kind': 'polygon', 'original_vertices_xy': actual.tolist()}
    x0, y0, x1, y1 = box(controls.get('native_bounds', [0,0,width,height]), width, height)
    take = np.zeros(shape, dtype=bool)
    take[y0:y1,x0:x1] = True
    return take, {'kind': 'rectangle', 'native_bounds_xyxy': [x0,y0,x1,y1]}


def summarize_angle_field(field, requested, controls):
    count = int(requested.sum())
    retained = requested & field.supported
    n = int(retained.sum())
    options = controls.get('weighted_by_modulation', True)
    require(type(options) is bool, 'Weight by modulation must be an explicit switch.')
    if n == 0:
        array = np.array([])
        return RegionalOrder(0, count, None, None, None, None, array, array, 0)
    phase = np.angle(field.direction[retained])
    amplitude = field.magnitude[retained]
    weights = amplitude if options else np.ones_like(amplitude)
    base = np.average(np.exp(1j * phase), weights=weights)
    coherence = float(np.abs(base))
    correction = 2 * field.harmonic
    noise_radius = np.average(np.sin(np.minimum(field.phase_error[retained],np.pi/2)), weights=weights)
    threshold = optional_number(controls, 'region_coherence_floor', .07, .0001, .999)
    precision = None if coherence < threshold else float(np.arcsin(min(noise_radius / coherence, 1))) / correction
    angular = None if coherence < threshold else float(np.angle(base) / correction)
    groups = ndimage.label(retained)[1]
    return RegionalOrder(n, count, angular, coherence, precision, float(np.mean(amplitude)), phase / correction, weights, int(groups))


def circular_histogram(order, harmonic, controls):
    bins = optional_integer(controls, 'orientation_histogram_bins', 18, 4, 72)
    limit = np.pi / harmonic
    distribution, boundaries = np.histogram(order.angles % limit, bins=bins, range=(0, limit), weights=order.weights)
    counts, _ = np.histogram(order.angles % limit, bins=bins, range=(0, limit))
    total = float(distribution.sum())
    output = []
    for i, (a, b) in enumerate(zip(boundaries, boundaries[1:])):
        output.append({'minimum_axis_degrees': float(np.rad2deg(a)), 'maximum_axis_degrees': float(np.rad2deg(b)),
                       'native_observations': int(counts[i]), 'modulation_mass': float(distribution[i]),
                       'relative_evidence': float(distribution[i] / total) if total > 0 else None})
    return output


def regional_order(field, controls):
    requested, geometry = region_support(field, controls)
    summary = summarize_angle_field(field, requested, controls)
    return dict(summary.public(field.harmonic), original_sha256=field.acquisition.fingerprint, native_region=geometry,
                physical_corner_coverage_gaps=int((requested & ~field.supported).sum()),
                weighted_axis_distribution=circular_histogram(summary, field.harmonic, controls))


def region_tiles(field, controls):
    size = optional_integer(controls, 'tile_native_side_px', 16, 2, 256)
    height, width = field.acquisition.shape
    required = optional_number(controls, 'tile_minimum_native_coverage', .8, .02, 1.0)
    x0, y0, x1, y1 = box(controls.get('native_bounds', [0,0,width,height]), width, height)
    require(((x1 - x0 + size - 1) // size) * ((y1 - y0 + size - 1) // size) <= 1000,
            'Use a smaller region or wider tiles for a full report.', 413)
    rows = []
    field_support = field.supported
    period = 2 * field.harmonic
    for y in range(y0,y1,size):
        upper = min(y1,y+size)
        for x in range(x0,x1,size):
            right = min(x1,x+size)
            captured = field_support[y:upper, x:right]
            count = int(captured.sum())
            area = int(captured.size)
            result = {'native_box_xyxy': [x,y,right,upper], 'native_support_count': count,
                      'native_needed_count': area, 'coverage': count / area}
            if count and count / area >= required:
                phasor = np.angle(field.direction[y:upper,x:right][captured])
                center = np.mean(np.exp(1j * phasor))
                result.update(physical_coherence=float(np.abs(center)), rotating_axis_degrees=float(np.rad2deg(np.angle(center)) / period),
                              recorded_modulation=quantiles(field.magnitude[y:upper,x:right][captured]))
            else:
                result.update(physical_coherence=None, rotating_axis_degrees=None)
            rows.append(result)
    accepted = [item for item in rows if item['rotating_axis_degrees'] is not None]
    return {'original_source_sha256': field.acquisition.fingerprint, 'tile_side_native_px': size,
            'minimum_actual_coverage': required, 'available_tiles': len(accepted), 'all_tiles': len(rows),
            'measured_coherence': quantiles([item['physical_coherence'] for item in accepted]), 'physical_tile_rows': rows}


def material_boundary_normals(path):
    points = path.points
    derivative = np.roll(points, -1, axis=0) - np.roll(points, 1, axis=0)
    if not path.closed:
        derivative[0] = points[1] - points[0]
        derivative[-1] = points[-1] - points[-2]
    length = np.linalg.norm(derivative, axis=1)
    require(np.all(length > 0), 'The native boundary cannot have a vanishing local tangent.')
    tangent = np.column_stack((derivative[:,0], -derivative[:,1])) / length[:,None]
    normals = np.column_stack((-tangent[:,1], tangent[:,0]))
    return tangent, normals


def offset_path(path, offset, field):
    tangent, normals = material_boundary_normals(path)
    sense = 1 if path.signed_double_area > 0 else -1
    native_normals = normals * [1,-1]
    centers = path.points
    one = centers + offset * sense * native_normals
    other = centers - offset * sense * native_normals
    shape = field.acquisition.shape
    for patch in (one, other):
        xs, ys = patch.T
        require(np.all((xs >= 0) & (ys >= 0) & (xs < shape[1]) & (ys < shape[0])),
                'Keep both sampling lanes inside the original image.')
    from .geometry import NativePath
    return (NativePath(one, path.physical_pitch, 'interior side of actual boundary', path.closed),
            NativePath(other, path.physical_pitch, 'exterior side of actual boundary', path.closed), tangent, normals)


def local_anchor_measurement(direction, support, harmonic, target):
    principal = np.rad2deg(np.angle(direction)) / (2 * harmonic)
    reference = np.rad2deg(np.arctan2(target[:,1], target[:,0]))
    difference = circular_error(principal, reference, 180.0 / harmonic)
    return np.where(support, difference, np.nan)


def boundary_report(field, controls):
    raw_vertices = array_of(controls.get('vertices_xy'), 'Observed boundary vertices', 2, 48)
    periodic = controls.get('closed_boundary', False)
    require(type(periodic) is bool, 'The boundary closure control must be boolean.')
    sample = optional_number(controls, 'sample_spacing_px', .85, .15, 10)
    axis_path = polygon(raw_vertices, field.acquisition.shape, field.acquisition.pitch, sample, closed=periodic)
    offset = optional_number(controls, 'comparison_side_offset_px', 2.4, .2, 30)
    side_a, side_b, tangent, normals = offset_path(axis_path, offset, field)
    a, b = path_samples(field, side_a, 'linear'), path_samples(field, side_b, 'linear')
    paired = a.supported & b.supported
    raw_difference = np.angle(b.directions * np.conj(a.directions))
    actual = np.rad2deg(np.abs(raw_difference)) / (2 * field.harmonic)
    acute = optional_number(controls, 'wall_minimum_angle_degrees', 24, .1, 89.9)
    marked = paired & (actual >= acute)
    inside_alignment = local_anchor_measurement(a.directions, a.supported, field.harmonic, tangent)
    outside_alignment = local_anchor_measurement(b.directions, b.supported, field.harmonic, tangent)
    out = []
    for i, (inside, outside) in enumerate(zip(a.traces(field.harmonic), b.traces(field.harmonic))):
        out.append({'boundary_original_xy': axis_path.points[i].tolist(), 'tangent_stage_xy': tangent[i].tolist(),
                    'outward_stage_normal_xy': normals[i].tolist(), 'inside_native': inside, 'outside_native': outside,
                    'relative_axis_change_degrees': numerical(actual[i]) if paired[i] else None,
                    'touches_distinct_domains': bool(marked[i]) if paired[i] else None,
                    'inside_angle_to_wall_degrees': numerical(inside_alignment[i]),
                    'outside_angle_to_wall_degrees': numerical(outside_alignment[i])})
    return {'original_source_sha256': field.acquisition.fingerprint, 'boundary_native_geometry': axis_path.public(),
            'both_sides_observed_count': int(paired.sum()), 'declared_boundary_angle_degrees': acute,
            'physical_wall_segments': contiguous_segments(marked, periodic), 'unsupported_segments': contiguous_segments(~paired, periodic),
            'wall_span_actual_um': float(np.sum(np.broadcast_to(sample * field.acquisition.pitch, marked.shape)[marked])),
            'jointly_observed_angle_changes': quantiles(actual[paired]), 'measured_boundary_sections': out}
