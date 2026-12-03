"""Quantify real polarimeter reference offsets, axis evidence, and held markers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contracts import array_of, box, number, optional_number, require, text
from .geometry import circular_error
from .polarimetry import numerical, quantiles


@dataclass(frozen=True)
class CalibrationScene:
    identity: str
    kind: str
    pixel_pitch_um: float
    declared_sample_material: str
    known_regions: list[dict]


@dataclass(frozen=True)
class ReferenceAxis:
    key: str
    actual_native_box: tuple[int, int, int, int]
    known_angle_degrees: float
    measured_optical_angle_degrees: float | None
    mean_optical_noise_deg: float | None
    amplitude_weight: float
    intended: str
    counts: tuple[int, int]
    independent_fingerprint: str


@dataclass(frozen=True)
class AnalyzerCalibration:
    angle_correction_degrees: float
    data_coherence: float
    empirical_error_deg: float
    physical_order_period_deg: float
    fit_reference_ids: tuple[str, ...]
    checked_real_reference_count: int
    accepted_reference_limit_deg: float

    def public(self):
        return {'camera_correction_to_add_deg':self.angle_correction_degrees,
                'geometric_corrected_axis_period_deg':self.physical_order_period_deg,
                'known_training_reference_ids':list(self.fit_reference_ids),
                'mean_phase_coherence':self.data_coherence,'empirical_original_training_error_deg':self.empirical_error_deg,
                'native_blind_test_regions':self.checked_real_reference_count,
                'physical_holdout_acceptance_limit_deg':self.accepted_reference_limit_deg}


def scene(field, optional_regions=None):
    specimen=field.acquisition
    entries=specimen.metadata.get('calibration_regions') if optional_regions is None else optional_regions
    regions=array_of(entries,'Original analyzer reference sites',3,56)
    require(sum(row.get('role')=='fit' for row in regions)>=2 and any(row.get('role')=='holdout' for row in regions),
            'Include at least two measured calibration sites and an actual held-out original site.')
    return CalibrationScene(specimen.key,specimen.microscope,specimen.pitch,specimen.material,regions)


def this_region(field,row,minimum_fraction):
    height,width=field.acquisition.shape
    label=text(row.get('id'),'Original analyzer reference ID',80)
    location=box(row.get('box_xyxy'),width,height,'Native reference box')
    expected=number(row.get('known_angle_degrees'),'Measured nominal axis of this physical reference',-360,360)
    intended=text(row.get('role'),'Stage reference role',16)
    require(intended in ('fit','holdout'),'Unknown calibration evidence role.')
    x0,y0,x1,y1=location
    detector=field.supported[y0:y1,x0:x1]
    count,total=int(detector.sum()),detector.size
    if count==0 or count/total<minimum_fraction:
        return ReferenceAxis(label,location,expected,None,None,0.,intended,(count,total),field.acquisition.fingerprint)
    phase=field.direction[y0:y1,x0:x1][detector]
    amplitude=np.abs(phase)
    direction=phase/np.maximum(amplitude,1e-12)
    z=np.mean(direction)
    problem=2*field.harmonic
    mean_angle=float(np.rad2deg(np.angle(z))/problem)
    band=field.phase_error[y0:y1,x0:x1][detector]
    factor=np.abs(z)
    if factor<.5:
        return ReferenceAxis(label,location,expected,None,None,0.,intended,(count,total),field.acquisition.fingerprint)
    uncertainty=np.arcsin(np.minimum(np.mean(np.sin(band))/factor,1.))
    weight=float(np.median(amplitude)*factor)
    return ReferenceAxis(label,location,expected,mean_angle,float(np.rad2deg(uncertainty)/problem),weight,intended,
                         (count,total),field.acquisition.fingerprint)


def raw_calibration(field,controls):
    specimen=scene(field,controls.get('calibration_regions'))
    coverage=optional_number(controls,'minimum_reference_coverage',.75,.1,1)
    native=[this_region(field,row,coverage) for row in specimen.known_regions]
    actual={item.key for item in native}
    require(len(actual)==len(native),'The measured calibration charts reused a reference ID.')
    training=[item for item in native if item.intended=='fit' and item.measured_optical_angle_degrees is not None]
    require(len(training)>=2,'The actual original support did not retain two admissible known axes.')
    m=2*field.harmonic
    difference=np.array([item.known_angle_degrees-item.measured_optical_angle_degrees for item in training])
    phase=np.deg2rad(m*difference)
    weights=np.array([item.amplitude_weight for item in training])
    fit=np.average(np.exp(1j*phase),weights=weights)
    coherence=float(np.abs(fit))
    correction=float(np.rad2deg(np.angle(fit))/m)
    errors=circular_error(difference,correction,180.0/field.harmonic)
    residual=float(np.sqrt(np.average(errors**2,weights=weights)))
    maxerr=optional_number(controls,'reference_axis_accept_limit_deg',.5,.005,89)
    require(coherence>=.7,'The calibrated original references require incompatible camera zero corrections.')
    matched=AnalyzerCalibration(correction,coherence,residual,180.0/field.harmonic,tuple(item.key for item in training),
                                sum(item.intended=='holdout' and item.measured_optical_angle_degrees is not None for item in native),maxerr)
    return matched,native


def reference_decision(calibration,row):
    report={'reference_id':row.key,'known_native_angle_deg':row.known_angle_degrees,
            'actual_uncorrected_deg':row.measured_optical_angle_degrees,'native_original_sha256':row.independent_fingerprint,
            'intended_role':row.intended,'covered_reference_sites':row.counts[0], 'expected_reference_sites':row.counts[1],
            'native_bounds_xyxy':list(row.actual_native_box)}
    if row.measured_optical_angle_degrees is None:
        return dict(report,normalized_reference_outcome='pending native support',signed_difference_deg=None)
    observed=row.measured_optical_angle_degrees+calibration.angle_correction_degrees
    circumference=calibration.physical_order_period_deg
    error=(observed-row.known_angle_degrees+circumference/2)%circumference-circumference/2
    allowed=calibration.accepted_reference_limit_deg
    spread=calibration.empirical_error_deg+row.mean_optical_noise_deg
    if abs(error)-spread>allowed:
        result='inconsistent native reference'
    elif abs(error)+spread<=allowed:
        result='supported as declared'
    else:
        result='pending physical uncertainty'
    return dict(report,calibrated_camera_angle_deg=observed,signed_difference_deg=float(error),
                expected_retained_degrees=spread,normalized_reference_outcome=result)


def fit_known_axes(field, controls):
    calibration,reference=raw_calibration(field,controls)
    verified=[reference_decision(calibration,row) for row in reference]
    residual=[item['signed_difference_deg'] for item in verified if item['signed_difference_deg'] is not None]
    held=[item for item in verified if item['intended_role']=='holdout']
    outcome=[item['normalized_reference_outcome'] for item in held]
    if 'inconsistent native reference' in outcome:
        disposition='independent reference fails'
    elif all(item=='supported as declared' for item in outcome):
        disposition='independently calibrated'
    else:
        disposition='pending original reference certainty'
    return {'original_source_sha256':field.acquisition.fingerprint,'actual_calibration':calibration.public(),
            'native_optical_reference_rows':verified,'reference_status':disposition,
            'empirical_error_summary_deg':quantiles(residual)}


def analyze_angles(field,raw_controls):
    fit=fit_known_axes(field,raw_controls)
    starts=[]
    actual=fit['actual_calibration']['camera_correction_to_add_deg']
    scope=field.acquisition.microscope
    for exposure in field.acquisition.exposures:
        explicit=exposure.angle
        true_theta=explicit+actual
        starts.append({'actual_original_sha256':field.acquisition.file_hashes[exposure.file],'id':exposure.id,'native_angle_deg':explicit,
                       'recalibrated_stage_angle_deg':true_theta,'analyzer_role_at_site':scope})
    return dict(fit, confirmed_calibrated_analyzer_states=starts)


def compare_calibrators(field, companion, controls):
    require(field.harmonic==companion.harmonic,'Compare only the same family of independently qualified polarimeter states.')
    require(field.acquisition.fingerprint!=companion.acquisition.fingerprint,'Select a new calibration exposure set.')
    first,readings_a=raw_calibration(field,controls)
    second,readings_b=raw_calibration(companion,controls)
    combined_error=first.empirical_error_deg+second.empirical_error_deg
    actual=circular_error(first.angle_correction_degrees,second.angle_correction_degrees,first.physical_order_period_deg)
    budget=optional_number(controls,'maximum_calibration_change_deg',.65,.005,45)
    worst=actual+combined_error
    guaranteed=worst<=budget
    lower=max(0,actual-combined_error)
    state='observed drift larger than the limit' if lower>budget else 'observed camera agreement' if guaranteed else 'pending optical calibration certificate'
    return {'native_source_sha256':field.acquisition.fingerprint,'native_return_sha256':companion.acquisition.fingerprint,
            'known_camera_offset_difference_deg':actual,'allowed_calibration_drift_deg':budget,'worst_estimated_drift_deg':worst,
            'confirmed_lower_drift_deg':lower,'physical_disposition':state,
            'first_calibration':first.public(),'independent_calibration':second.public(),
            'first_native_references':[reference_decision(first,row) for row in readings_a],
            'independent_native_references':[reference_decision(second,row) for row in readings_b]}


def calibration_reference_health(field, controls):
    row=field.acquisition.metadata
    declared=row.get('calibration_regions',[])
    summary=[]
    height,width=field.acquisition.shape
    for entry in array_of(declared,'Recorded calibration references',1,56):
        x0,y0,x1,y1=box(entry.get('box_xyxy'),width,height,'Native reference grid')
        measured=[]
        for lane in field.planes:
            kept=lane.support[y0:y1,x0:x1]
            pixels=lane.intensity[y0:y1,x0:x1]
            point=lane.optical_uncertainty[y0:y1,x0:x1]
            measured.append({'native_exposure':lane.identity,'recorded_angle_deg':lane.angle,
                             'calibration_evidence_pixels':int(kept.sum()),'count_cells':int(kept.size),
                             'native_range_of_calibrated_intensity':quantiles(pixels[kept]),
                             'absolute_code_uncertainty_fraction':quantiles(point[kept])})
        summary.append({'reference':entry.get('id'),'actual_native_box_xyxy':[x0,y0,x1,y1],
                        'broad_known_axis_degrees':entry.get('known_angle_degrees'),'native_support_by_analyzer':measured})
    return {'source_fingerprint':field.acquisition.fingerprint,
            'source_label':field.acquisition.label,'original_calibration_observations':summary}
