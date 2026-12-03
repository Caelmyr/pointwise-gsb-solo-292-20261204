"""Compare physical easy axes with new biased-polarization originals."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .contracts import (array_of, number, optional_integer, optional_number,
                        position, require, text)
from .geometry import circular_error
from .polarimetry import detector_point, numerical, quantiles
from .topology import chosen_path, path_samples, signed_winding


def permitted_turn_range(phase, uncertainty, physical_angle, period):
    arc = float(circular_error(phase, physical_angle, period))
    return max(0.0, arc - uncertainty), min(period / 2, arc + uncertainty)


def axis_state(field, x, y, expected, tolerance, radius=0):
    hh, ww = field.acquisition.shape
    x, y = position([x, y], ww, hh, 'Expected anchor')
    col, row = round(x), round(y)
    x0, x1 = max(0, col - radius), min(ww, col + radius + 1)
    y0, y1 = max(0, row - radius), min(hh, row + radius + 1)
    supported = field.supported[y0:y1, x0:x1]
    mode = field.harmonic
    protected = supported.size == int(np.count_nonzero(supported))
    output = {'expected_angle_degrees': expected, 'reference_tolerance_degrees': tolerance,
              'original_source_sha256': field.acquisition.fingerprint,
              'native_anchor_xy': [col, row], 'requested_support_radius_px': radius,
              'covered_native_pixels': int(supported.sum()), 'requested_native_pixels': int(supported.size),
              'complete_registered_support': protected, 'phase_harmonic': mode,
              'native_point_reading': detector_point(field, [col, row])}
    if not supported.any():
        return dict(output, status='pending', reason='There is no current original support at the named axis site.')
    direction = field.direction[y0:y1, x0:x1][supported]
    error = np.rad2deg(field.phase_error[y0:y1, x0:x1][supported]) / (2 * mode)
    phase = np.rad2deg(np.angle(direction)) / (2 * mode)
    period = 180.0 / mode
    rows = []
    for angle, band, (iy, ix) in zip(phase, error, np.argwhere(supported)):
        lhs, rhs = permitted_turn_range(angle, band, expected, 180)
        if mode == 2:
            other_lhs, other_rhs = permitted_turn_range(angle + 90.0, band, expected, 180)
            lhs, rhs = min(lhs, other_lhs), max(rhs, other_rhs)
        rows.append({'native_xy': [int(x0 + ix), int(y0 + iy)], 'phase_equivalence_degrees': period,
                     'axis_in_principal_equivalence_degrees': float(angle),
                     'absolute_error_range_degrees': [float(lhs), float(rhs)],
                     'can_satisfy': bool(lhs <= tolerance), 'guaranteed': bool(rhs <= tolerance)})
    output['physically_possible_error_bounds'] = [min(row['absolute_error_range_degrees'][0] for row in rows),
                                                 max(row['absolute_error_range_degrees'][1] for row in rows)]
    output['supported_anchor_pixels'] = rows
    if any(not row['can_satisfy'] for row in rows):
        return dict(output, status='reject', reason='At least one original point proves the current easy axis differs.')
    if protected and all(row['guaranteed'] for row in rows):
        return dict(output, status='accept', reason='The entire recorded area supports the required physical axis.')
    return dict(output, status='pending', reason='Current original support or absolute angular identity is incomplete.')


def anchoring_report(field, controls):
    x, y = position(controls.get('site_xy', [field.acquisition.columns // 2, field.acquisition.rows // 2]),
                    field.acquisition.columns, field.acquisition.rows, 'Named easy-axis site')
    expected = optional_number(controls, 'expected_axis_degrees', 5.443099, -360, 360)
    tol = optional_number(controls, 'angle_tolerance_degrees', 8.0, .05, 89.9)
    radius = optional_integer(controls, 'anchor_box_radius_px', 0, 0, 9)
    return axis_state(field, x, y, expected, tol, radius)


def expected_sites(field, raw_sites, tolerance):
    rows = []
    for row in array_of(raw_sites, 'Independently specified anchoring sites', 1, 64):
        x, y = position(row.get('native_xy'), field.acquisition.columns, field.acquisition.rows, 'Physical anchoring site')
        angle = number(row.get('required_degrees'), 'Known material boundary angle', -360, 360)
        radius = row.get('radius_px', 0)
        require(type(radius) is int and 0 <= radius <= 5, 'Anchor averaging radius is out of range.')
        label = text(row.get('name', f'Anchor {len(rows)+1}'), 'Anchor site label')
        same = axis_state(field, x, y, angle, tolerance, radius)
        rows.append(dict(same, label=label))
    return rows


def anchoring_lattice(field, controls):
    tolerance = optional_number(controls, 'angle_tolerance_degrees', 8, .1, 89)
    conditions = expected_sites(field, controls.get('sites'), tolerance)
    counts = {key: sum(row['status'] == key for row in conditions) for key in ('accept', 'reject', 'pending')}
    return {'independent_sources_sha256': [field.acquisition.fingerprint], 'native_anchor_count': len(conditions),
            'physical_results': conditions, 'acceptance_tolerance_degrees': tolerance, 'counts': counts,
            'complete_material_boundary': counts['reject'] == 0 and counts['pending'] == 0}


def select_witness_value(first, second, first_covers, second_covers):
    result = np.where(second_covers, second, first)
    return np.where(first_covers | second_covers, result, np.nan)


def read_witness_pair(primary, revisit, controls):
    require(primary.harmonic == revisit.harmonic == 2, 'Open two independent crossed-polarizer originals.')
    require(primary.acquisition.fingerprint != revisit.acquisition.fingerprint,
            'A copy of the same capture is not a new original.')
    require(primary.acquisition.material == revisit.acquisition.material,
            'These original cameras observed different physical film.')
    require(primary.acquisition.shape == revisit.acquisition.shape and primary.acquisition.pitch == revisit.acquisition.pitch,
            'First put both original captures on one verified native spatial grid.')
    path = chosen_path(primary, controls)
    sampling = controls.get('sampling_method', 'nearest')
    base, current = path_samples(primary, path, sampling), path_samples(revisit, path, sampling)
    both = base.supported & current.supported
    discrepancy = np.abs(np.angle(current.directions * np.conj(base.directions)))
    tolerance = np.deg2rad(optional_number(controls, 'visit_overlap_limit_optical_degrees', 5, .25, 180))
    contradicted = both & (discrepancy > tolerance + base.errors + current.errors)
    accepted = (base.supported | current.supported) & ~contradicted
    samples = replace(base,
                      directions=select_witness_value(base.directions, current.directions, base.supported, current.supported),
                      amplitude=select_witness_value(base.amplitude, current.amplitude, base.supported, current.supported),
                      errors=select_witness_value(base.errors, current.errors, base.supported, current.supported),
                      supported=accepted)
    provenance = [
        'contradicted' if conflict else 'independent return' if follow else 'initial observation' if first else 'absent'
        for first, follow, conflict in zip(base.supported, current.supported, contradicted)
    ]
    result = signed_winding(primary, samples, controls, provenance=provenance)
    if contradicted.any():
        result.update(decision='inconsistent', signed_charge=None,
                      reason='The same supported position has incompatible crossed-polarization observations.')
    return dict(result, native_revisit_fingerprint=revisit.acquisition.fingerprint,
                native_material_id=primary.acquisition.material, overlapping_measured_samples=int(both.sum()),
                inconsistent_original_points=[base.original_xy[index].tolist() for index in np.flatnonzero(contradicted)],
                overlap_difference_optical_degrees=quantiles(np.rad2deg(discrepancy[both])))


def signed_axis_comparison(first, second, controls):
    require(first.acquisition.material == second.acquisition.material, 'Identify the same physical topic on both originals.')
    require(first.acquisition.shape == second.acquisition.shape, 'The axes of separate grids cannot share native coordinates.')
    require(first.acquisition.fingerprint != second.acquisition.fingerprint, 'Select two independent acquisitions.')
    require(first.harmonic == second.harmonic, 'Select the same optical phase convention in both visits.')
    position_xy = controls.get('site_xy', [first.acquisition.columns // 2, first.acquisition.rows // 2])
    raw = detector_point(first, position_xy)
    anchor = raw['axis_in_principal_equivalence_degrees']
    if anchor is None:
        return {'status': 'pending', 'reason': 'The reference visit has no supported direction here.', 'reference_point': raw}
    current = anchoring_report(second, controls | {'expected_axis_degrees': anchor, 'site_xy': position_xy})
    return {'status': current['status'], 'reference_point': raw, 'current_anchor': current,
            'actual_signed_axis_motion_degrees': numerical(circular_error(current['native_point_reading']['axis_in_principal_equivalence_degrees'], anchor, 180))
            if current['native_point_reading']['axis_in_principal_equivalence_degrees'] is not None else None}
