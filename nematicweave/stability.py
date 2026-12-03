"""Leave-one-angle replay and hold-out evidence of actual detector model stability."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contracts import array_of, box, optional_integer, optional_number, require
from .polarimetry import calibrated_planes, design_matrix, fit_field, numerical, quantiles
from .topology import chosen_path, path_samples, signed_winding


@dataclass(frozen=True)
class PredictiveCheck:
    native_id: str
    held_raw_plane: object
    model: object
    earlier_phase: object
    original_harmonic: int

    def observed(self):
        held=self.held_raw_plane
        radians=np.deg2rad(held.angle*2*self.original_harmonic)
        sign=-1.0 if self.original_harmonic==2 else 1.0
        predicted=self.model.base+sign*(np.cos(radians)*self.model.q+np.sin(radians)*self.model.u)
        available=(self.model.supported & held.support)
        error=predicted-held.intensity
        return available,error


def leave_one_exposure(field,controls):
    acquired=field.acquisition
    selected=controls.get('exposure_ids') or [item.id for item in acquired.exposures]
    require(4<=len(selected)<=16,'Retain at least four actual analyzer settings for leave-one-out prediction.')
    originals=calibrated_planes(acquired,controls|{'exposure_ids':selected})
    by_name={row.identity:row for row in originals}
    requested=controls.get('holdout_exposure_ids',selected)
    require(set(requested)<=set(selected) and len(set(requested))==len(requested),
            'Each held original must be a distinct selected physical exposure.')
    for name in requested:
        remaining=[item for item in selected if item!=name]
        proto=fit_field(acquired,controls|{'exposure_ids':remaining})
        yield PredictiveCheck(name,by_name[name],proto,field,field.harmonic)


def optical_holdouts(field, controls):
    rows,cols=field.acquisition.shape
    x0,y0,x1,y1=box(controls.get('native_bounds',[0,0,cols,rows]),cols,rows,'Native prediction region')
    clips=np.s_[y0:y1,x0:x1]
    tolerance=optional_number(controls,'holdout_optical_residual_limit',.006,1e-7,.5)
    output=[]
    for visit in leave_one_exposure(field,controls):
        a,b=visit.observed()
        valid=a[clips]
        actual=b[clips][valid]
        measured=int(valid.sum());failed=int(np.count_nonzero(np.abs(actual)>tolerance))
        worst=None
        if measured:
            y,x=np.unravel_index(int(np.argmax(np.where(valid,np.abs(b[clips]),-1))),valid.shape)
            worst={'qualified_native_xy':[int(x0+x),int(y0+y)],'bad_measured_fraction':float(b[y0+y,x0+x])}
        raw=visit.native_id
        phase_model_error=np.abs(np.angle(visit.model.direction[clips]*np.conj(field.direction[clips])))
        output.append({'held_native_analyzer':raw,'held_photo_angle_deg':visit.held_raw_plane.angle,
                       'predicted_and_observed_native_count':measured,'native_independent_outliers':failed,
                       'held_example_largest_local_error':worst, 'observed_signed_holdout_error':quantiles(actual),
                       'held_comparison_rms':float(np.sqrt(np.mean(actual**2))) if measured else None,
                       'axis_stability_with_reduced_exposures_deg':quantiles(np.rad2deg(phase_model_error[valid])/(2*field.harmonic)),
                       'qualification':'held original below observed error limit' if measured and not failed else 'inconsistent independently held original' if failed else 'pending common native support'})
    return {'native_observer_original_sha256':field.acquisition.fingerprint,'physical_held_model_threshold':tolerance,
            'native_comparison_window_xyxy':[x0,y0,x1,y1],'actual_independent_analyzer_holdouts':output}


def contour_holdouts(field,controls):
    path=chosen_path(field,controls)
    original=path_samples(field,path,controls.get('sampling_method','nearest'))
    primary=signed_winding(field,original,controls)
    relation=[]
    for test in leave_one_exposure(field,controls):
        leave=path_samples(test.model,path,controls.get('sampling_method','nearest'))
        changed=signed_winding(test.model,leave,controls)
        raw_test,errors=test.observed()
        xy=path.points
        ix=np.rint(xy[:,0]).astype(int)
        iy=np.rint(xy[:,1]).astype(int)
        relevant=raw_test[iy,ix]
        restricted=changed['signed_charge']
        stable=None if primary['signed_charge'] is None or restricted is None else abs(primary['signed_charge']-restricted)<=1e-7
        row={'held_native_exposure':test.native_id,'estimate_from_remaining_sources':changed['decision'],
             'actual_remaining_signed_charge':restricted,'is_physical_change_resolved':stable,
             'common_native_proof_sites':int(relevant.sum()),'truth_coverage_after_removal':changed['supported_samples'],
             'native_held_curve_predictions':quantiles(errors[iy[relevant],ix[relevant]]),
             'exact_camera_evidence_needed_on_next_visit':changed['missing_segments']}
        relation.append(row)
    return {'actual_camera_original_sha256':field.acquisition.fingerprint,'previous_all_camera_contour_charge':primary['signed_charge'],
            'total_sites_in_actual_native_trace':primary['source_sample_count'],'actual_native_optical_ring':primary['closed_path'],
            'truth_from_independent_native_angle_holdouts':relation}


def camera_state_independence(field,controls):
    angles=np.array([entry.angle for entry in field.planes])
    harmonic=field.harmonic
    active=design_matrix(angles,harmonic)
    radius=optional_number(controls,'minimum_optical_angle_separation_deg',.6,.01,60.)
    period=180.0/harmonic
    aliases=[]
    for i in range(len(angles)):
        for j in range(i+1,len(angles)):
            delta=(angles[i]-angles[j]+period/2)%period-period/2
            if abs(delta)<=radius:
                a,b=field.planes[i],field.planes[j]
                both=a.support & b.support
                raw=(a.intensity-b.intensity)[both]
                aliases.append({'first_actual_analyzer':a.identity,'second_actual_analyzer':b.identity,
                                'observed_state_angle_difference_deg':float(delta), 'overlap_source_samples':int(both.sum()),
                                'independent_raw_signal_difference':quantiles(raw)})
    full=int(np.linalg.matrix_rank(active))
    essential=[]
    for i,row in enumerate(field.planes):
        different=np.arange(len(field.planes))!=i
        after=int(np.linalg.matrix_rank(active[different]))
        if after<full:
            essential.append(row.identity)
    return {'current_acquisition_sha256':field.acquisition.fingerprint,'spectral_model_harmonic':harmonic,
            'applied_optical_state_period_deg':period,'native_state_minimum_distinguishability_deg':radius,
            'native_all_exposures_angle_model_rank':full,'exclusive_native_angle_states':essential,
            'actual_independent_exposures_near_same_orientation':aliases,'angle_design_condition':numerical(np.linalg.cond(active))}
