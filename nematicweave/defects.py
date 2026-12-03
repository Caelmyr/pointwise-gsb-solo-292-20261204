"""Survey signed optical winding around the original lattice."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from .contracts import (array_of, box, optional_integer, optional_number,
                        position, require)
from .geometry import nearest_coordinates
from .polarimetry import numerical, quantiles
from .topology import chosen_path, path_samples, signed_winding


@dataclass(frozen=True)
class DefectSurvey:
    field: object
    sample_radius: int
    charge_superposition: np.ndarray
    status: np.ndarray
    confidence_width: np.ndarray
    largest_edge_turn: np.ndarray
    x_coordinates: np.ndarray
    y_coordinates: np.ndarray
    optical_limit: float
    minimum_touch: int

    @property
    def supported(self):
        return self.status == 0

    @property
    def nonzero(self):
        return self.supported & (np.abs(self.charge_superposition) > 1e-9)


SURVEY_REASON = {
    0: 'closed native observation',
    1: 'part of the requested native perimeter is missing',
    2: 'a supported adjacent pair exceeds its physical turn limit',
    3: 'the physical closure interval does not contain a unique nematic charge',
}


def local_perimeter(radius):
    x0 = np.arange(-radius, radius + 1)
    steps = [
        np.column_stack((x0, np.repeat(radius, len(x0)))),
        np.column_stack((np.repeat(radius, 2 * radius), np.arange(radius - 1, -radius - 1, -1))),
        np.column_stack((np.arange(radius - 1, -radius - 1, -1), np.repeat(-radius, 2 * radius))),
        np.column_stack((np.repeat(-radius, 2 * radius - 1), np.arange(-radius + 1, radius))),
    ]
    return np.concatenate(steps, axis=0)


def search_rectangle(field, controls, radius):
    height, width = field.acquisition.shape
    patch = controls.get('native_bounds')
    if patch is None:
        patch = [radius, radius, width - radius, height - radius]
    x0, y0, x1, y1 = box(patch, width, height, 'Defect survey window')
    require(x0 >= radius and y0 >= radius and x1 <= width - radius and y1 <= height - radius,
            'The survey window needs its complete native edge on every side.')
    stride = optional_integer(controls, 'survey_step_px', 1, 1, 16)
    yy, xx = np.mgrid[y0:y1:stride, x0:x1:stride]
    require(yy.size <= 100_000, 'Narrow the region or increase survey sample spacing.', 413)
    return xx, yy


def perimeter_chunk(field, xx, yy, offsets, optmax):
    shape = xx.shape
    flat_x, flat_y = xx.ravel(), yy.ravel()
    last_x, last_y = flat_x + offsets[-1, 0], flat_y + offsets[-1, 1]
    lower = np.zeros(flat_x.size)
    upper = np.zeros_like(lower)
    largest = np.zeros_like(lower)
    seen = np.ones(flat_x.size, dtype=bool)
    accept = np.ones_like(seen)
    for dx, dy in offsets:
        x, y = flat_x + dx, flat_y + dy
        good = field.supported[y, x] & field.supported[last_y, last_x]
        observed = np.angle(field.direction[y, x] * np.conj(field.direction[last_y, last_x]))
        uncertainty = field.phase_error[y, x] + field.phase_error[last_y, last_x]
        lo, hi = observed - uncertainty, observed + uncertainty
        seen &= good
        accept &= ~good | ((lo <= optmax) & (hi >= -optmax))
        lower += np.where(good, np.maximum(lo, -optmax), 0.)
        upper += np.where(good, np.minimum(hi, optmax), 0.)
        largest = np.maximum(largest, np.where(good, np.abs(observed), 0.))
        last_x, last_y = x, y
    total_factor = 4 * np.pi * field.harmonic
    lower /= total_factor
    upper /= total_factor
    width = upper - lower
    lower_bound = np.ceil(2 * lower - 1e-10)
    upper_bound = np.floor(2 * upper + 1e-10)
    status = np.zeros_like(seen, dtype=np.uint8)
    status[~seen] = 1
    status[seen & ~accept] = 2
    status[seen & accept & (lower_bound != upper_bound)] = 3
    charge = np.where(status == 0, .5 * lower_bound, np.nan)
    return tuple(item.reshape(shape) for item in (charge, status, width, largest))


def survey_defects(field, controls):
    upperbound = max(1, min(field.acquisition.shape) // 5)
    radius = optional_integer(controls, 'perimeter_half_width_px', min(4, upperbound), 1, upperbound)
    optmax = np.deg2rad(optional_number(controls, 'maximum_optical_edge_turn_degrees', 178, 5, 179.999))
    xx, yy = search_rectangle(field, controls, radius)
    charge, status, width, largest = perimeter_chunk(field, xx, yy, local_perimeter(radius), optmax)
    minimum = optional_integer(controls, 'minimum_component_touches', 2, 1, 100)
    return DefectSurvey(field, radius, charge, status, width, largest, xx, yy, optmax, minimum)


def contour_path_report(survey, x, y):
    field = survey.field
    radius = survey.sample_radius
    controls = {'vertices_xy': [[x-radius,y+radius], [x+radius,y+radius], [x+radius,y-radius], [x-radius,y-radius]],
                'maximum_optical_edge_turn_degrees': float(np.rad2deg(survey.optical_limit)),
                'sample_spacing_px': 1.0}
    path = chosen_path(field, controls)
    samples = path_samples(field, path, 'nearest')
    inspected = signed_winding(field, samples, controls)
    return {'source_xy': [x, y], 'signed_charge': inspected['signed_charge'], 'decision': inspected['decision'],
            'native_support_count': inspected['supported_samples'], 'native_closed_transition_count': len(inspected['edges_with_native_touches']),
            'actual_edge_optical_degrees': [row['phase_change_degrees'] for row in inspected['edges_with_native_touches']]}


def isolated_components(survey):
    charges = survey.charge_superposition
    pitch = survey.field.acquisition.pitch
    specimens = []
    for number in np.unique(charges[survey.nonzero]):
        belongs = survey.supported & (np.abs(charges - number) < 1e-8)
        labels, count = ndimage.label(belongs, structure=np.ones((3, 3), dtype=bool))
        for label in range(1, count + 1):
            shell = labels == label
            points = int(shell.sum())
            if points < survey.minimum_touch:
                continue
            xs, ys = survey.x_coordinates[shell], survey.y_coordinates[shell]
            xs_mean, ys_mean = float(np.mean(xs)), float(np.mean(ys))
            width, turn = survey.confidence_width[shell], survey.largest_edge_turn[shell]
            centre_distance = (xs - xs_mean) ** 2 + (ys - ys_mean) ** 2
            selected = int(np.argmin(centre_distance + np.maximum(width, 0.0)))
            chosen_x, chosen_y = int(xs[selected]), int(ys[selected])
            inspected = contour_path_report(survey, chosen_x, chosen_y)
            specimens.append({'component_id': len(specimens) + 1, 'contour_area_count': points,
                              'independently_replayed': inspected, 'signed_charge': float(number),
                              'centre_original_xy': [xs_mean, ys_mean], 'material_centre_um': [xs_mean * pitch, ys_mean * pitch],
                              'contained_grid_bounds_xyxy': [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                              'worst_measured_adjacent_phase_turn_degrees': float(np.rad2deg(turn.max())),
                              'observed_charge_uncertainty_width': quantiles(width)})
    return specimens


def survey_report(survey):
    sites = isolated_components(survey)
    saturation = [{'status': value, 'reason': label, 'count': int((survey.status == value).sum())}
                  for value, label in SURVEY_REASON.items()]
    return {'current_original_sha256': survey.field.acquisition.fingerprint,
            'survey_perimeter_half_width_px': survey.sample_radius,
            'reported_charge_components': sites, 'components_total': len(sites),
            'surveyed_native_estimate_count': int(survey.charge_superposition.size),
            'unique_closed_observations': int(survey.supported.sum()), 'perimeter_reason_counts': saturation,
            'native_survey_limits': [int(survey.x_coordinates.min()), int(survey.y_coordinates.min()),
                                     int(survey.x_coordinates.max()) + 1, int(survey.y_coordinates.max()) + 1],
            'ambiguous_short_cut_count': int((survey.status == 2).sum())}


def associate_components(first, second, threshold_um):
    found = []
    available = []
    eligible_left = set()
    eligible_right = set()
    for i, one in enumerate(first):
        for j, other in enumerate(second):
            if one['signed_charge'] != other['signed_charge']:
                continue
            distance = float(np.linalg.norm(np.subtract(one['material_centre_um'], other['material_centre_um'])))
            if distance <= threshold_um:
                available.append({'first': i, 'second': j, 'distance_um': distance})
                eligible_left.add(i)
                eligible_right.add(j)
    if not available:
        return [], [], []
    costs = np.full((len(first), len(second) + len(first)), 5 * threshold_um + 1)
    for i in range(len(first)):
        costs[i, len(second) + i] = threshold_um + 1
    for edge in available:
        costs[edge['first'], edge['second']] = edge['distance_um']
    rows, columns = linear_sum_assignment(costs)
    for i, j in zip(rows, columns):
        if j < len(second) and costs[i,j] <= threshold_um:
            found.append({'from_component': first[i]['component_id'], 'to_component': second[j]['component_id'],
                          'same_sign': first[i]['signed_charge'], 'minimum_stage_motion_um': float(costs[i,j]),
                          'stage_delta_um': np.subtract(second[j]['material_centre_um'], first[i]['material_centre_um']).tolist()})
    return found, sorted(eligible_left), sorted(eligible_right)


def verify_visits(fields, controls):
    require(2 <= len(fields) <= 12, 'Choose two to twelve microscope visits.')
    primary = fields[0]
    require(len({field.acquisition.fingerprint for field in fields}) == len(fields), 'Each tracked visit must be an independent actual original.')
    require(all(field.acquisition.material == primary.acquisition.material for field in fields), 'Track signed defects only on the same actual film.')
    require(all(field.harmonic == primary.harmonic for field in fields), 'Each observation must use the same optical harmonic.')
    require(all(field.acquisition.pitch == primary.acquisition.pitch and field.acquisition.shape == primary.acquisition.shape for field in fields),
            'First verify that all movie visits are registered at the same native pitch and coordinates.')
    window = optional_number(controls, 'maximum_revisit_step_um', 22.0, .25, 5e3)
    surveys = [survey_defects(field, controls) for field in fields]
    all_sites = [isolated_components(survey) for survey in surveys]
    steps = []
    for i, ((first, later), (left, right)) in enumerate(zip(zip(fields[:-1], fields[1:]), zip(all_sites[:-1], all_sites[1:]))):
        joined, left_eligible, right_eligible = associate_components(left, right, window)
        for row in joined:
            row['consistent_in_same_charge'] = True
        left_links = {row['from_component'] for row in joined}
        right_links = {row['to_component'] for row in joined}
        untracked = [record['component_id'] for record in left if record['component_id'] not in left_links]
        new = [record['component_id'] for record in right if record['component_id'] not in right_links]
        steps.append({'from_visit': i+1, 'to_visit': i+2, 'original_from_sha256': first.acquisition.fingerprint,
                      'original_to_sha256': later.acquisition.fingerprint, 'linked_observations': joined,
                      'left_candidate_count': len(left_eligible), 'right_candidate_count': len(right_eligible),
                      'unconfirmed_prior_components': untracked, 'new_or_unconfirmed_current_components': new})
    return {'same_material': primary.acquisition.material, 'visits': [survey_report(survey) for survey in surveys],
            'maximum_stage_motion_um_per_visit': window, 'native_tracks': steps}
