"""Calibrated analyzer reconstruction and measured support on the camera grid."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .contracts import (array_of, number, optional_integer, optional_number,
                        position, require)


REASON_CODES = {
    0: 'supported',
    1: 'fewer than three usable native observations',
    2: 'dependent analyzer settings',
    3: 'residual outside the recorded optical limit',
    4: 'modulation below the configured physical floor',
    5: 'calibrated phase uncertainty above the limit',
}


@dataclass(frozen=True)
class AnalyzerPlane:
    identity: str
    angle: float
    intensity: np.ndarray
    support: np.ndarray
    optical_uncertainty: np.ndarray
    covered: np.ndarray
    dark: np.ndarray
    flat: np.ndarray
    clipped: np.ndarray


@dataclass(frozen=True)
class DirectionField:
    acquisition: object
    harmonic: int
    q: np.ndarray
    u: np.ndarray
    base: np.ndarray
    magnitude: np.ndarray
    residual: np.ndarray
    phase_error: np.ndarray
    observations: np.ndarray
    status: np.ndarray
    source_lanes: np.ndarray
    planes: tuple[AnalyzerPlane, ...]

    @property
    def supported(self):
        return self.status == 0

    @property
    def direction(self):
        return self.q + 1j * self.u

    @property
    def axial_radians(self):
        return np.angle(self.direction) / (2 * self.harmonic)


def selected_exposures(acquisition, controls):
    ids = controls.get('exposure_ids')
    if ids is None:
        return acquisition.exposures
    entries = array_of(ids, 'Selected independent exposures', 3, len(acquisition.exposures))
    require(all(isinstance(item, str) for item in entries) and len(set(entries)) == len(entries),
            'Select each real exposure at most once.')
    chosen = set(entries)
    require(chosen <= {item.id for item in acquisition.exposures}, 'A chosen exposure is missing from this original.')
    return tuple(item for item in acquisition.exposures if item.id in chosen)


def calibrated_planes(acquisition, controls):
    assert acquisition.microscope in ('biased', 'crossed')
    threshold = optional_integer(controls, 'saturation_adu', 65000, 1024, 65535)
    minimum_span = optional_integer(controls, 'minimum_reference_span_adu', 1024, 16, 60000)
    tolerance = optional_number(controls, 'detector_accuracy_adu', 2.0, 0.5, 512)
    angular_zero = optional_number(controls, 'angle_zero_degrees', 0.0, -180, 180)
    returned = []
    for item in selected_exposures(acquisition, controls):
        values = acquisition.planes[item.file].astype(float)
        dark = acquisition.planes[item.dark_file].astype(float)
        flat = acquisition.planes[item.flat_file].astype(float)
        native = acquisition.covers[item.support_file]
        span = flat - dark
        clipped = (values >= threshold) | (flat >= threshold) | (dark >= threshold)
        good = native & (span >= minimum_span) & ~clipped & (values >= dark - tolerance)
        intensity = np.full(values.shape, np.nan)
        np.divide(values - dark, span * item.exposure_factor, out=intensity, where=good)
        optical_uncertainty = np.full(values.shape, np.nan)
        # All three detector readings contribute to normalization. Bound the
        # resulting fractional perturbation, including the dark subtraction.
        np.divide(tolerance * (2 + 2 * np.abs(intensity * item.exposure_factor)),
                  np.maximum(span - 2 * tolerance, 1) * item.exposure_factor,
                  out=optical_uncertainty, where=good)
        returned.append(AnalyzerPlane(item.id, item.angle + angular_zero, intensity,
                                      good, optical_uncertainty, native, dark, flat, clipped))
    return tuple(returned)


def design_matrix(angles, harmonic):
    radians = np.deg2rad(2 * harmonic * np.asarray(angles, dtype=float))
    sign = -1.0 if harmonic == 2 else 1.0
    return np.column_stack((np.ones_like(radians), sign * np.cos(radians), sign * np.sin(radians)))


def observation_strata(planes):
    codes = np.zeros(planes[0].support.shape, dtype=np.uint32)
    for index, sample in enumerate(planes):
        codes |= np.left_shift(sample.support.astype(np.uint32), index)
    return codes


def strata_fit(planes, matrix, controls):
    maximum_condition = optional_number(controls, 'maximum_analyzer_condition', 40.0, 1.5, 1e4)
    stacked = np.stack([lane.intensity for lane in planes])
    tolerance = np.stack([lane.optical_uncertainty for lane in planes])
    values = observation_strata(planes)
    shape = values.shape
    base, q, u, residual, qerror, uerror = [np.full(shape, np.nan) for _ in range(6)]
    status = np.ones(shape, dtype=np.uint8)
    used = np.zeros(shape, dtype=np.uint8)
    for raw in np.unique(values):
        covered = values == raw
        useful = [i for i in range(len(planes)) if int(raw) & (1 << i)]
        used[covered] = len(useful)
        if len(useful) < 3:
            continue
        design = matrix[useful]
        if np.linalg.matrix_rank(design) < 3 or np.linalg.cond(design) > maximum_condition:
            status[covered] = 2
            continue
        reading = stacked[useful][:, covered]
        absolute = tolerance[useful][:, covered]
        pseudoinverse = np.linalg.pinv(design)
        estimate = pseudoinverse @ reading
        discrepancy = design @ estimate - reading
        base[covered], q[covered], u[covered] = estimate
        residual[covered] = np.max(np.abs(discrepancy), axis=0)
        envelope = np.abs(pseudoinverse) @ absolute
        qerror[covered], uerror[covered] = envelope[1:]
        status[covered] = 0
    return (base, q, u, residual, qerror, uerror, status, used, values)


def fit_field(acquisition, controls):
    require(acquisition.microscope in ('crossed', 'biased'), 'Select a polarized microscope original.')
    planes = calibrated_planes(acquisition, controls)
    harmonic = 2 if acquisition.microscope == 'crossed' else 1
    matrix = design_matrix([lane.angle for lane in planes], harmonic)
    base, q, u, residual, qerror, uerror, status, used, lanes = strata_fit(planes, matrix, controls)
    magnitude = np.hypot(q, u)
    uncertainty_radius = np.hypot(qerror, uerror)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.divide(uncertainty_radius, magnitude)
    phase_error = np.arcsin(np.minimum(ratio, 1))
    max_residual = optional_number(controls, 'maximum_fit_residual', 0.012, 1e-6, .5)
    floor = optional_number(controls, 'minimum_modulation', 0.012, 1e-6, .5)
    max_phase = np.deg2rad(optional_number(controls, 'maximum_phase_error_degrees', 28, 0.1, 89.9))
    status[(status == 0) & (residual > max_residual)] = 3
    status[(status == 0) & (magnitude < floor)] = 4
    status[(status == 0) & (phase_error > max_phase)] = 5
    return DirectionField(acquisition, harmonic, q, u, base, magnitude, residual,
                          phase_error, used, status, lanes, planes)


def numerical(value, precision=8):
    return round(float(value), precision) if np.isfinite(value) else None


def quantiles(values):
    useful = np.asarray(values)
    useful = useful[np.isfinite(useful)]
    if useful.size == 0:
        return {'minimum': None, 'p05': None, 'median': None, 'p95': None, 'maximum': None}
    return dict(zip(('minimum', 'p05', 'median', 'p95', 'maximum'),
                    np.quantile(useful, [0, .05, .5, .95, 1]).tolist()))


def map_readout(field):
    used = field.supported
    return {
        'real_source_sha256': field.acquisition.fingerprint,
        'camera_model': field.acquisition.microscope,
        'physical_phase_harmonic': field.harmonic,
        'input_observations': [lane.identity for lane in field.planes],
        'image_shape': list(field.acquisition.shape),
        'known_samples': int(np.count_nonzero(used)),
        'physical_reasons': [{'code': idx, 'reason': name, 'count': int(np.count_nonzero(field.status == idx))}
                             for idx, name in REASON_CODES.items()],
        'modulation_fraction': quantiles(field.magnitude[used]),
        'baseline_fraction': quantiles(field.base[used]),
        'calibrated_fit_discrepancy': quantiles(field.residual[used]),
        'phase_error_degrees': quantiles(np.rad2deg(field.phase_error[used])),
        'axial_equivalence_degrees': 180 / field.harmonic,
    }


def detector_point(field, xy):
    x, y = position(xy, field.acquisition.columns, field.acquisition.rows)
    col, row = round(x), round(y)
    exposures = []
    for entry, concentration in zip(field.acquisition.exposures, field.planes):
        if entry.id != concentration.identity:
            entry = field.acquisition.exposure(concentration.identity)
        exposures.append({
            'id': entry.id, 'camera_x_y': [col, row], 'native_angle_degrees': entry.angle,
            'raw_adu': int(field.acquisition.planes[entry.file][row, col]),
            'dark_adu': int(concentration.dark[row, col]), 'flat_adu': int(concentration.flat[row, col]),
            'original_mask_admits_sample': bool(concentration.covered[row, col]),
            'center_has_calibrated_reading': bool(concentration.support[row, col]),
            'calibrated_fraction': numerical(concentration.intensity[row, col]),
            'optical_uncertainty': numerical(concentration.optical_uncertainty[row, col]),
        })
    supported = bool(field.supported[row, col])
    return {'column_row': [col, row], 'physical_position_um': [col * field.acquisition.pitch, row * field.acquisition.pitch],
            'support': REASON_CODES[int(field.status[row, col])], 'input_exposures': exposures,
            'q': numerical(field.q[row, col]) if supported else None,
            'u': numerical(field.u[row, col]) if supported else None,
            'axis_in_principal_equivalence_degrees': numerical(np.rad2deg(field.axial_radians[row, col])) if supported else None,
            'axis_bound_degrees': numerical(np.rad2deg(field.phase_error[row, col]) / (2 * field.harmonic)) if supported else None,
            'fit_residual': numerical(field.residual[row, col])}


def exposure_report(acquisition, controls):
    planes = calibrated_planes(acquisition, controls)
    harmonic = 2 if acquisition.microscope == 'crossed' else 1
    matrix = design_matrix([lane.angle for lane in planes], harmonic)
    returned = []
    for sample in planes:
        raw = acquisition.exposure(sample.identity)
        good = sample.support
        returned.append({
            'physical_original': raw.public(), 'calibrated_angle_degrees': sample.angle,
            'source_mask_pixels': int(np.count_nonzero(sample.covered)),
            'saturated_point_count': int(np.count_nonzero(sample.clipped & sample.covered)),
            'calibrated_point_count': int(np.count_nonzero(good)),
            'dark_code_range': quantiles(sample.dark[sample.covered]),
            'calibration_span_adu': quantiles((sample.flat - sample.dark)[sample.covered]),
            'normalized_adu_fraction': quantiles(sample.intensity[good]),
            'normalized_detector_error': quantiles(sample.optical_uncertainty[good]),
            'native_exposure_sha256': acquisition.file_hashes[raw.file],
            'native_support_sha256': acquisition.file_hashes[raw.support_file],
        })
    pairs = []
    angles = np.asarray([item.angle for item in planes])
    for i, j in combinations(range(len(planes)), 2):
        period = 180 / harmonic
        delta = (abs(angles[j] - angles[i])) % period
        closure = min(delta, period - delta)
        if abs(closure - period / 2) > .75:
            continue
        good = planes[i].support & planes[j].support
        pairs.append({'first': planes[i].identity, 'second': planes[j].identity,
                      'shared_native_samples': int(good.sum()),
                      'opposing_sum_fraction': quantiles((planes[i].intensity + planes[j].intensity)[good])})
    return {'rank_of_recorded_angle_design': int(np.linalg.matrix_rank(matrix)),
            'condition_of_recorded_angle_design': numerical(np.linalg.cond(matrix)),
            'exposures': returned, 'physically_opposing_pairs': pairs}
