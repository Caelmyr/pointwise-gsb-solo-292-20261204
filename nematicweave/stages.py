"""Read independent optical stage markers and quantify native-plane registration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contracts import (array_of, choice, optional_integer, optional_number, position,
                        require)
from .geometry import weighted_sample
from .polarimetry import numerical, quantiles


@dataclass(frozen=True)
class Marker:
    name: str
    searched_xy: tuple[float, float]
    actual_xy: np.ndarray | None
    raw_peak_code: int
    established_background_code: float
    supported_count: int
    radius_of_gyration: float | None
    principal_widths_px: tuple[float, float] | None
    reason: str

    @property
    def supported(self):
        return self.actual_xy is not None

    def public(self, pitch):
        return {'marker': self.name, 'nominal_original_xy': list(self.searched_xy),
                'actual_original_xy': self.actual_xy.tolist() if self.supported else None,
                'actual_stage_um': (self.actual_xy * pitch).tolist() if self.supported else None,
                'maximum_original_code': self.raw_peak_code,
                'estimated_original_background_adu': self.established_background_code,
                'supported_neighborhood_pixels': self.supported_count,
                'profile_second_moment_radius_px': self.radius_of_gyration,
                'principal_widths_px': list(self.principal_widths_px) if self.principal_widths_px is not None else None,
                'status': self.reason}


@dataclass(frozen=True)
class StageTransform:
    kind: str
    linear: np.ndarray
    offset: np.ndarray
    confidence_radius_px: float

    @property
    def determinant(self):
        return float(np.linalg.det(self.linear))

    @property
    def rotation_deg(self):
        u, _, vt = np.linalg.svd(self.linear)
        basis = u @ vt
        return float(np.rad2deg(np.arctan2(basis[1, 0], basis[0, 0])))

    def apply(self, points):
        return points @ self.linear + self.offset

    def unapply(self, points):
        return (points - self.offset) @ np.linalg.inv(self.linear)

    def public(self, pitch):
        principal = np.linalg.svd(self.linear, compute_uv=False)
        return {'model': self.kind, 'matrix_native_rows': self.linear.tolist(), 'shift_native_px': self.offset.tolist(),
                'shift_native_um': (self.offset * pitch).tolist(), 'physical_rotation_degrees_ccw': self.rotation_deg,
                'handedness_preserved': self.determinant > 0, 'area_ratio': self.determinant,
                'principal_stretches': principal.tolist(), 'fit_uncertainty_radius_um': self.confidence_radius_px * pitch}


def marker_center(name, raw, pivot, radius, amplitude_gate, dark=None, support=None):
    pitchless_shape = raw.shape
    x, y = position(pivot, pitchless_shape[1], pitchless_shape[0], 'Optical marker position')
    left, right = max(0, int(x) - radius), min(pitchless_shape[1], int(x) + radius + 1)
    top, bottom = max(0, int(y) - radius), min(pitchless_shape[0], int(y) + radius + 1)
    yy, xx = np.mgrid[top:bottom, left:right]
    crop = raw[top:bottom, left:right].astype(float)
    allowed = np.ones_like(crop, dtype=bool) if support is None else support[top:bottom, left:right]
    shell = ((xx == left) | (xx == right - 1) | (yy == top) | (yy == bottom - 1)) & allowed
    darkness = None if dark is None else dark[top:bottom, left:right].astype(float)
    if darkness is None:
        baseline = float(np.median(crop[shell])) if shell.any() else 0.0
        measured = crop - baseline
    else:
        baseline = float(np.median(darkness[allowed])) if allowed.any() else 0.0
        measured = crop - darkness
    signal = np.maximum(0, measured)
    usable = allowed & (signal > amplitude_gate)
    peak = int(crop[allowed].max()) if allowed.any() else 0
    count = int(usable.sum())
    if count < 4:
        return Marker(name, (x, y), None, peak, baseline, count, None, None, 'insufficient recorded bright support')
    useful_mass = np.where(usable, signal, 0.)
    total = useful_mass.sum()
    coordinates = np.stack((xx, yy), axis=-1)
    centre = np.sum(coordinates * useful_mass[:, :, None], axis=(0, 1)) / total
    if np.any(centre - np.array([left, top]) < 0.8) or np.any(np.array([right - 1, bottom - 1]) - centre < 0.8):
        return Marker(name, (x, y), None, peak, baseline, count, None, None, 'recorded marker reaches its native window boundary')
    centred = coordinates - centre
    covariance = (centred.reshape(-1, 2).T * useful_mass.ravel()) @ centred.reshape(-1, 2) / total
    values = np.maximum(np.linalg.eigvalsh(covariance), 0)
    radius_of_gyration = float(np.sqrt(values.sum()))
    sizes = tuple(float(np.sqrt(value)) for value in values)
    return Marker(name, (x, y), centre, peak, baseline, count, radius_of_gyration, sizes, 'measurable original marker')


def fiducial_group(raw, positions, controls, prefix):
    radius = optional_integer(controls, 'marker_search_radius_px', 4, 2, 24)
    gate = optional_number(controls, 'marker_signal_floor_adu', 250.0, 1, 65000)
    return [marker_center(f'{prefix}-{index+1}', raw, pivot, radius, gate) for index, pivot in enumerate(positions)]


def fit_transform(source, target, mode, measurement_error):
    require(len(source) == len(target), 'The source and return must use matching measured points.')
    m = len(source)
    minimum = 1 if mode == 'translation' else 3
    require(m >= minimum, 'There are too few measured marker pairs for this transform.')
    src, dst = source.mean(axis=0), target.mean(axis=0)
    s = source - src
    t = target - dst
    linear = np.eye(2)
    if mode != 'translation':
        require(np.linalg.matrix_rank(s) == 2, 'The source fiducials cannot establish two independent directions.')
        if mode == 'affine':
            linear = np.linalg.lstsq(s, t, rcond=None)[0]
        else:
            u, signed, vt = np.linalg.svd(s.T @ t)
            eye = np.eye(2)
            eye[1, 1] = np.linalg.det(u @ vt)
            linear = u @ eye @ vt
            if mode == 'similarity':
                factor = float(np.sum(signed * np.diag(eye)) / np.sum(s ** 2))
                require(.4 <= factor <= 2.5, 'The physical scale factor is outside the supported range.')
                linear *= factor
    require(np.linalg.det(linear) > 0, 'The observations require an undeclared mirror reversal.')
    require(np.linalg.cond(linear) <= 4.0, 'The proposed transform is excessively anisotropic.')
    offset = dst - src @ linear
    fixed = source @ linear + offset
    residuals = np.linalg.norm(fixed - target, axis=1)
    return StageTransform(mode, linear, offset, float(max(np.max(residuals), measurement_error)))


def selected_fit_markers(controls, count):
    default = [index for index in range(count - 1)]
    indices = array_of(controls.get('fit_indices', default), 'Fit marker indices', 1, count - 1)
    require(all(type(value) is int and 0 <= value < count for value in indices), 'A fit marker index is outside the native set.')
    require(len(set(indices)) == len(indices), 'Each marker may be counted only once.')
    return set(indices)


def stage_alignment(acquisition, controls):
    require(acquisition.microscope == 'stage', 'Open a paired original stage witness archive.')
    first = acquisition.witness['normal-native.png']
    second = acquisition.witness['return-native.png']
    current = fiducial_group(second, acquisition.metadata['return_marker_expected_rounded'], controls, 'return')
    source = fiducial_group(first, acquisition.metadata['source_marker_expected_rounded'], controls, 'source')
    plan = selected_fit_markers(controls, len(source))
    source_selected = []
    target_selected = []
    for i in sorted(plan):
        require(source[i].supported and current[i].supported, f'Marker {i + 1} cannot support the chosen fit.')
        source_selected.append(current[i].actual_xy)
        target_selected.append(source[i].actual_xy)
    mode = choice(controls.get('transform', 'rigid'), ('translation', 'rigid', 'similarity', 'affine'), 'Stage registration model')
    error = optional_number(controls, 'marker_uncertainty_px', .04, .0001, 4.0)
    transform = fit_transform(np.asarray(source_selected), np.asarray(target_selected), mode, error)
    limit = optional_number(controls, 'independent_marker_limit_um', 1.0, .005, 4000)
    readouts = []
    for index in range(len(source)):
        a, b = source[index], current[index]
        summary = {'fit_used': index in plan, 'source': a.public(acquisition.pitch), 'current': b.public(acquisition.pitch)}
        if a.supported and b.supported:
            mapped = transform.apply(b.actual_xy)
            delta = mapped - a.actual_xy
            gross = float(np.linalg.norm(delta) * acquisition.pitch)
            summary.update({'returned_point_in_reference_xy': mapped.tolist(), 'original_delta_px': delta.tolist(),
                            'relative_distance_um': gross, 'holds_nominal_limit': gross <= limit})
        else:
            summary['holds_nominal_limit'] = None
        readouts.append(summary)
    checked = [row['holds_nominal_limit'] for row in readouts if not row['fit_used']]
    conclusion = 'incompatible independent marker' if False in checked else 'pending independent marker' if None in checked else 'independently registered'
    return {
        'source_original_sha256': acquisition.fingerprint,
        'current_to_reference': transform.public(acquisition.pitch),
        'independent_limit_um': limit, 'independent_decision': conclusion,
        'observed_markers': readouts,
        'fit_distances_um': quantiles([row['relative_distance_um'] for row in readouts if row['fit_used']]),
        'independent_distances_um': quantiles([row['relative_distance_um'] for row in readouts if not row['fit_used'] and 'relative_distance_um' in row]),
    }


def mapping_from_report(report):
    row = report['current_to_reference']
    return StageTransform(row['model'], np.asarray(row['matrix_native_rows']), np.asarray(row['shift_native_px']), 0.)


def paired_axis_discrepancy(base, returned, transform, controls):
    require(base.harmonic == returned.harmonic, 'Both original fields must use the same optical phase model.')
    require(base.acquisition.material == returned.acquisition.material, 'Compare optical returns of the same actual film.')
    require(np.isclose(base.acquisition.pitch, returned.acquisition.pitch), 'These images have different physical detector pitch.')
    height, width = base.acquisition.shape
    pitch = base.acquisition.pitch
    yy, xx = np.indices((height, width))
    original = np.column_stack((xx.ravel(), yy.ravel()))
    coordinates = transform.unapply(original)
    signals, covered, _, _ = weighted_sample(returned.direction, returned.supported, coordinates)
    matched = covered.reshape(height, width) & base.supported
    period = 2 * base.harmonic
    rotate = np.deg2rad(transform.rotation_deg)
    warped = signals.reshape(height, width) * np.exp(1j * period * rotate)
    difference = np.rad2deg(np.angle(warped * np.conj(base.direction))) / period
    threshold = optional_number(controls, 'axis_difference_limit_degrees', 8.0, .1, 89)
    failed = np.abs(difference) > threshold
    return {'reference_sha256': base.acquisition.fingerprint, 'other_original_sha256': returned.acquisition.fingerprint,
            'registered_both_originals_count': int(matched.sum()), 'base_supported': int(base.supported.sum()),
            'large_axis_change_count': int(np.count_nonzero(matched & failed)),
            'camera_to_reference_pose': transform.public(pitch), 'physical_axis_error_degrees': quantiles(difference[matched]),
            'max_difference_site': _largest_axis_difference(difference, matched, coordinates, pitch, width)}


def _largest_axis_difference(difference, supported, coordinates, pitch, width):
    if not supported.any():
        return None
    idx = int(np.argmax(np.where(supported, np.abs(difference), -1)))
    y, x = divmod(idx, width)
    return {'base_original_xy': [x, y], 'base_um': [x * pitch, y * pitch],
            'same_site_in_actual_return_xy': coordinates[idx].tolist(), 'axial_change_degrees': numerical(difference[y, x])}
