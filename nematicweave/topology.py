"""Trace supported axial turns and expose uncertainty on contour connections."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .contracts import choice, optional_integer, optional_number, require
from .geometry import circle, contiguous_segments, longest_run, nearest_coordinates, polygon, weighted_sample
from .polarimetry import numerical


@dataclass(frozen=True)
class PathObservation:
    path: object
    directions: np.ndarray
    amplitude: np.ndarray
    errors: np.ndarray
    supported: np.ndarray
    original_xy: np.ndarray
    dependencies: np.ndarray | None

    def traces(self, harmonic, provenance=None):
        returned = []
        for index, point in enumerate(self.path.points):
            seen = bool(self.supported[index])
            item = {
                'sample': index, 'drawn_xy': point.tolist(),
                'original_xy': self.original_xy[index].tolist(),
                'supported': seen,
                'optical_phase_degrees': numerical(np.rad2deg(np.angle(self.directions[index]))) if seen else None,
                'director_axis_degrees': numerical(np.rad2deg(np.angle(self.directions[index])) / (2 * harmonic)) if seen else None,
                'modulation': numerical(self.amplitude[index]) if seen else None,
                'phase_error_degrees': numerical(np.rad2deg(self.errors[index])) if seen else None,
            }
            if self.dependencies is not None:
                item['native_neighbors_xy'] = self.dependencies[index].tolist()
            if provenance is not None:
                item['sensor_role'] = provenance[index]
            returned.append(item)
        return returned


def chosen_path(field, controls, closed=True):
    shape = field.acquisition.shape
    pitch = field.acquisition.pitch
    if controls.get('vertices_xy') is not None:
        spacing = optional_number(controls, 'sample_spacing_px', 0.9, 0.25, 6)
        return polygon(controls['vertices_xy'], shape, pitch, spacing, closed=closed)
    require(closed, 'Choose two or more points to define an open section.')
    default = field.acquisition.metadata.get('centers_xy', [])
    center = controls.get('center_xy') or (default[0] if default else [shape[1] // 2, shape[0] // 2])
    sample_count = optional_integer(controls, 'sample_count', 177, 16, 1536)
    radius = controls.get('radius_px', field.acquisition.metadata.get('ring_radius_px', min(shape) // 4))
    return circle(center, radius, sample_count, shape, pitch)


def path_samples(field, path, method):
    method = choice(method, ('nearest', 'linear'), 'Native sampling method')
    ys, xs = nearest_coordinates(path.points, field.acquisition.shape)
    original_xy = np.column_stack((xs, ys))
    if method == 'nearest':
        return PathObservation(path, field.direction[ys, xs], field.magnitude[ys, xs], field.phase_error[ys, xs],
                               field.supported[ys, xs], original_xy, None)
    directions, accepted, neighboring, weights = weighted_sample(field.direction, field.supported, path.points)
    phases, _, _, _ = weighted_sample(field.phase_error, field.supported, path.points)
    magnitudes = np.abs(directions)
    phases = np.arcsin(np.minimum(1, np.sin(phases)))
    return PathObservation(path, directions, magnitudes, phases, accepted, original_xy, neighboring)


def edge_phase_interval(first_angle, second_angle, first_error, second_error, limit):
    principal = np.angle(np.exp(1j * (second_angle - first_angle)))
    error = first_error + second_error
    candidates = []
    for extra in (-1, 0, 1):
        shift = principal + extra * 2 * np.pi
        lo, hi = max(-limit, shift - error), min(limit, shift + error)
        if lo <= hi:
            candidates.append((lo, hi))
    return float(principal), candidates


def adjacent_intervals(observations, limit):
    direction = observations.directions
    errors = observations.errors
    seen = observations.supported
    endpoint = len(seen) if observations.path.closed else len(seen) - 1
    evidence = []
    for index in range(endpoint):
        next_index = (index + 1) % len(seen)
        row = {'from_sample': index, 'to_sample': next_index,
               'native_from_xy': observations.original_xy[index].tolist(),
               'native_to_xy': observations.original_xy[next_index].tolist()}
        if not (seen[index] and seen[next_index]):
            evidence.append(dict(row, phase_change_degrees=None, phase_intervals_degrees=[], status='missing original'))
            continue
        nominal, arr = edge_phase_interval(np.angle(direction[index]), np.angle(direction[next_index]),
                                           errors[index], errors[next_index], limit)
        if not arr:
            status = 'exceeds measured edge limit'
        elif len(arr) > 1:
            status = 'branch ambiguity'
        else:
            status = 'supported'
        row['phase_change_degrees'] = numerical(np.rad2deg(nominal))
        row['phase_intervals_degrees'] = [[float(np.rad2deg(lo)), float(np.rad2deg(hi))] for lo, hi in arr]
        evidence.append(dict(row, status=status))
    return evidence


def total_interval(edges, harmonic):
    if any(item['status'] != 'supported' for item in edges):
        return None
    sum_lo, sum_hi = np.sum([row['phase_intervals_degrees'][0] for row in edges], axis=0)
    return [float(sum_lo / (720 * harmonic)), float(sum_hi / (720 * harmonic))]


def permitted_charge(bounds, harmonic, enforce_nematic):
    if bounds is None:
        return []
    unit = .5 if enforce_nematic else 1.0 / (2 * harmonic)
    first = math.ceil((bounds[0] - 1e-10) / unit)
    last = math.floor((bounds[1] + 1e-10) / unit)
    if last < first:
        return []
    require(last - first <= 64, 'The contour uncertainty is too broad for a closed signed report.')
    return [i * unit for i in range(first, last + 1)]


def signed_winding(field, observations, controls, *, provenance=None):
    require(observations.path.closed, 'Signed winding needs a closed original path.')
    limit = np.deg2rad(optional_number(controls, 'maximum_optical_edge_turn_degrees', 178.0, 5, 179.999))
    enforce = controls.get('require_nematic_quantization', True)
    require(type(enforce) is bool, 'The nematic half-integer constraint must be a switch.')
    edges = adjacent_intervals(observations, limit)
    bounds = total_interval(edges, field.harmonic)
    charges = permitted_charge(bounds, field.harmonic, enforce)
    all_known = bool(observations.supported.all())
    oversized = any(edge['status'] == 'exceeds measured edge limit' for edge in edges)
    if not all_known:
        reason = 'A closed physical turn is still unsupported.'
    elif oversized:
        reason = 'The actual adjacent phase cannot fit the one-edge limit.'
    elif len(charges) > 1:
        reason = 'The observed interval admits more than one allowed charge.'
    elif len(charges) == 1:
        reason = 'The complete supported contour closes on the reported charge.'
    elif bounds is not None:
        reason = 'No compatible physical charge follows from the closed optical phase interval.'
    else:
        reason = 'At least one optical edge can cross its branch boundary.'
    status = 'supported' if len(charges) == 1 else 'inconsistent' if oversized or bounds is not None and not charges else 'pending'
    return {
        'original_sha256': field.acquisition.fingerprint,
        'source_kind': field.acquisition.microscope, 'phase_harmonic': field.harmonic,
        'closed_path': observations.path.public(),
        'supported_samples': int(observations.supported.sum()),
        'source_sample_count': len(observations.supported),
        'missing_samples': int((~observations.supported).sum()),
        'longest_unmeasured_arc_in_samples': longest_run(~observations.supported, True),
        'missing_segments': contiguous_segments(~observations.supported, True),
        'decision': status, 'reason': reason, 'signed_charge': charges[0] if status == 'supported' else None,
        'supported_charge_band': bounds, 'possible_charge_values': charges,
        'samples': observations.traces(field.harmonic, provenance), 'edges_with_native_touches': edges,
    }


def read_loop(field, controls):
    path = chosen_path(field, controls)
    observations = path_samples(field, path, controls.get('sampling_method', 'nearest'))
    return signed_winding(field, observations, controls)


def read_section(field, controls):
    path = chosen_path(field, controls, closed=False)
    observations = path_samples(field, path, controls.get('sampling_method', 'nearest'))
    limit = np.deg2rad(optional_number(controls, 'maximum_optical_edge_turn_degrees', 178.0, 5, 179.999))
    distance = np.r_[0.0, np.cumsum(path.arcs)] * path.physical_pitch
    traced = [dict(row, distance_um=float(at)) for row, at in zip(observations.traces(field.harmonic), distance)]
    return {
        'original_sha256': field.acquisition.fingerprint,
        'open_path': path.public(), 'phase_harmonic': field.harmonic,
        'unchanged_original_distance_um': float(distance[-1]),
        'native_missing_segments': contiguous_segments(~observations.supported),
        'section_samples': traced, 'edges_with_native_touches': adjacent_intervals(observations, limit),
    }


def repeated_path_validation(a, b, controls):
    require(a.acquisition.material == b.acquisition.material,
            'Both originals must refer to the same physical sample.')
    require(a.harmonic == b.harmonic,
            'Compare the same physical phase convention at both sessions.')
    require(a.acquisition.shape == b.acquisition.shape and a.acquisition.pitch == b.acquisition.pitch,
            'The compared captures must first share verified native spatial calibration.')
    path = chosen_path(a, controls)
    method = controls.get('sampling_method', 'nearest')
    first, second = path_samples(a, path, method), path_samples(b, path, method)
    report_a, report_b = signed_winding(a, first, controls), signed_winding(b, second, controls)
    through = first.supported & second.supported
    result = {'first': report_a, 'second': report_b,
              'shared_measured_path_count': int(through.sum()), 'total_path_count': len(through),
              'independent_originals': a.acquisition.fingerprint != b.acquisition.fingerprint}
    require(result['independent_originals'], 'A byte-identical capture is not an independent return.')
    if report_a['decision'] == 'supported' and report_b['decision'] == 'supported':
        result['compare_decision'] = 'charge preserved' if report_a['signed_charge'] == report_b['signed_charge'] else 'charge changed'
    else:
        result['compare_decision'] = 'pending independent closing support'
    return result
