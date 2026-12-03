"""Use independent camera ticks and calibrated native sites to assess switching response."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .contracts import (array_of, box, number, optional_integer, optional_number,
                        require, text)
from .domains import summarize_angle_field
from .polarimetry import numerical, quantiles


@dataclass(frozen=True)
class ObservedVisit:
    field: object
    tick_ms: float
    stimulus: float
    clock_id: str
    shared_clock_uncertainty_ms: float

    @property
    def material(self):
        return self.field.acquisition.material

    def provenance(self):
        return {'native_sha256':self.field.acquisition.fingerprint,'time_actual_ms':self.tick_ms,
                'stimulus_native':self.stimulus,'recorded_clock':self.clock_id,
                'camera_clock_uncertainty_ms':self.shared_clock_uncertainty_ms}


@dataclass(frozen=True)
class TimeSeries:
    visits: tuple[ObservedVisit,...]
    bounds: tuple[int,int,int,int]
    region_magnitude: np.ndarray
    phase: np.ndarray
    quality: np.ndarray
    variance: np.ndarray
    valid: np.ndarray
    requested_count: int
    native_overlapping_sites: int
    spatial_frame: str

    @property
    def timestamps(self):
        return np.asarray([item.tick_ms for item in self.visits])

    @property
    def actual_stimulus(self):
        return np.asarray([item.stimulus for item in self.visits])

    @property
    def temporal_mass(self):
        return self.region_magnitude * self.quality

    @property
    def state(self):
        return self.region_magnitude*np.exp(1j*self.phase)


def visit_records(sources, controls):
    require(4<=len(sources)<=20,'Choose at least four and at most twenty actual optical visits.')
    baseline=sources[0].acquisition
    calibr=controls.get('observed_visit_input')
    if calibr is not None:
        calibr=array_of(calibr,'Independent acquisition clock and stimulus observations',len(sources),len(sources))
    output=[]
    seen=set()
    for i,field in enumerate(sources):
        item=field.acquisition
        require(item.material==baseline.material and item.shape==baseline.shape and np.isclose(item.pitch,baseline.pitch),
                'All visits must share the same physical material and detector calibration.')
        require(field.harmonic==sources[0].harmonic and item.fingerprint not in seen,
                'Each visit needs an independent exposure at the same optical phase harmonic.')
        known=item.metadata.get('visit_observation')
        require(isinstance(known,dict) or calibr is not None,'Each current camera step needs its original time and stimulus sample.')
        if calibr is not None:
            chosen=calibr[i]
            require(chosen.get('visit_original_sha256')==item.fingerprint,'The independent clock table does not match this original.')
            if known:
                require(all(chosen.get(k)==known.get(k) for k in ('time_ms','stimulus','clock_id')),
                        'The requested clock or stimulus replaces a different actual measurement.')
        else:
            chosen=known
        time=number(chosen.get('time_ms'),'Issued camera time',0,1e11)
        level=number(chosen.get('stimulus'),'Current observed drive level',-5000,5000)
        clock=text(chosen.get('clock_id'),'Recorded multi-visit clock',120)
        error=number(chosen.get('uncertainty_ms',.02),'Original time uncertainty in milliseconds',0,1000)
        output.append(ObservedVisit(field,time,level,clock,error))
        seen.add(item.fingerprint)
    require(len({entry.clock_id for entry in output})==1,'Qualify the independent acquisition clocks before comparing time.')
    output.sort(key=lambda value:value.tick_ms)
    require(all(a.tick_ms+a.shared_clock_uncertainty_ms<b.tick_ms-b.shared_clock_uncertainty_ms for a,b in zip(output,output[1:])),
            'Visit time bounds overlap or are physically out of order.')
    return tuple(output)


def time_series(fields, controls):
    visits=visit_records(fields,controls)
    width,height=fields[0].acquisition.columns,fields[0].acquisition.rows
    box_xy=box(controls.get('native_bounds',[0,0,width,height]),width,height,'Observed physical kinetic window')
    x0,y0,x1,y1=box_xy
    patch=np.zeros((height,width),dtype=bool)
    patch[y0:y1,x0:x1]=True
    overlap=patch.copy()
    for visit in visits:
        overlap &= visit.field.supported
    minimum=optional_number(controls,'temporal_minimum_coverage',.48,.01,1)
    core=int(overlap.sum())
    # A common observed site makes a true time comparison. Do not replace a
    # disappearing original pixel with a newly illuminated other site.
    matched = core>=minimum*int(patch.sum())
    use=overlap if matched else patch
    found=[]
    for visit in visits:
        observed=summarize_angle_field(visit.field,use,controls)
        fraction=observed.supported_count/int(use.sum())
        estimation=observed.uncertainty_rad
        passed=observed.coherence is not None and observed.mean_axis_rad is not None and estimation is not None
        native_amp=observed.weighted_optical_amplitude
        phase=None if observed.mean_axis_rad is None else 2*visit.field.harmonic*observed.mean_axis_rad
        found.append((native_amp,phase,observed.coherence,estimation,bool(passed and fraction>=minimum)))
    amplitude,phase,coherence,variance,valid=([np.asarray([item[i] for item in found],dtype=float) for i in range(4)]
                                             + [np.asarray([item[4] for item in found],dtype=bool)])
    return TimeSeries(visits,box_xy,amplitude,phase,coherence,variance,valid,int(patch.sum()),core,
                      'common currently measured original pixels' if matched else 'different observed subsets; no trusted common kinetic fit')


def observed_step(series,controls):
    trigger=int(np.argmax(np.abs(np.diff(series.actual_stimulus))))+1
    contrast=abs(series.actual_stimulus[trigger]-series.actual_stimulus[trigger-1])
    minimum=optional_number(controls,'minimum_native_stimulus_step',.2,.001,5000)
    require(contrast>=minimum,'The actual recorded stimulus does not contain a qualifying step.')
    first=series.visits[trigger-1]
    later=series.visits[trigger]
    earliest=first.tick_ms-first.shared_clock_uncertainty_ms
    latest=later.tick_ms+later.shared_clock_uncertainty_ms
    return trigger,(earliest,latest),float(contrast)


def optical_chord(series,trigger):
    before=np.flatnonzero(series.valid & (np.arange(len(series.valid))<trigger))
    after=np.flatnonzero(series.valid & (np.arange(len(series.valid))>=trigger))
    require(len(before)>0 and len(after)>1,'The original optical step has too little pre and post evidence.')
    reference=series.state[before].mean()
    stop=series.state[after[-min(3,len(after)):]].mean()
    difference=stop-reference
    required=.001
    require(abs(difference)>required,'The initial and final measured states are optically indistinguishable.')
    # One real projection dimension measures the optical state along its own
    # measured transition. The orthogonal residual records non-exponential paths.
    axis=difference/abs(difference)
    complex_projection=(series.state-reference)*np.conj(axis)/abs(difference)
    return np.real(complex_projection),np.imag(complex_projection),before,after,reference,stop


def threshold_observed_bracket(series,values,departure,gate):
    threshold=np.asarray(values)>=gate
    for previous,after in zip(range(departure-1,len(values)-1),range(departure,len(values))):
        if series.valid[previous] and series.valid[after] and not threshold[previous] and threshold[after]:
            first=series.visits[previous]
            second=series.visits[after]
            return [first.tick_ms-first.shared_clock_uncertainty_ms,second.tick_ms+second.shared_clock_uncertainty_ms]
    return None


def kinetic_model(series,controls):
    trigger,physical_start,level=observed_step(series,controls)
    observed,off_axis,before,after,reference,stop=optical_chord(series,trigger)
    enough=series.spatial_frame.startswith('common') and len(after)>=4
    time=series.timestamps
    prior=max(time[trigger-1],0)
    latest=time[trigger]
    if enough:
        weights=np.minimum(50,1./np.maximum(series.variance[after],.03))
        sample=time[after]
        value=observed[after]
        span=max(.01,time[-1]-prior)
        def residual(parameters):
            zero,log_delay,asymptote=parameters
            effective=np.maximum(sample-zero,0.)
            tau=np.exp(log_delay)
            candidate=asymptote*(1-np.exp(-effective/tau))
            return (value-candidate)*weights
        initial=np.asarray([(prior+latest)/2,np.log(max(span/4,.004)),1.])
        params=least_squares(residual,initial,bounds=([prior,np.log(.001),.30],[latest,np.log(max(1,span*15)),2.4]),
                             max_nfev=220,loss='soft_l1',f_scale=.8)
        start,log_delay,maximum=params.x
        n=params.fun.size
        measured_rms=float(np.linalg.norm(params.fun/weights)/np.sqrt(n))
        tau=float(np.exp(log_delay))
        validity=bool(params.success and np.linalg.matrix_rank(params.jac)==3 and measured_rms<=.25)
        delay=tau if validity else None
        fit={'fit_converged':validity,'measured_display_model':'independent common-site first-order response','start_ms':float(start),
             'observed_tau_ms':delay,'projected_asymptote':float(maximum),'actual_rms_over_recorded_observations':measured_rms,
             'axis_off_transition_max':float(np.max(np.abs(off_axis[after]))),'observations_count':n}
    else:
        fit={'fit_converged':False,'measured_display_model':'conditional curve unavailable without independently shared optical support',
             'start_ms':None,'observed_tau_ms':None,'observations_count':len(after)}
    threshold=optional_number(controls,'observed_response_fraction',.5,.03,.98)
    bracket=threshold_observed_bracket(series,observed,trigger,threshold)
    report=[]
    for i, visit in enumerate(series.visits):
        supported=bool(series.valid[i])
        predicted=None
        if fit['fit_converged']:
            predicted=fit['projected_asymptote']*(1-np.exp(-max(0,visit.tick_ms-fit['start_ms'])/fit['observed_tau_ms']))
        report.append(dict(visit.provenance(), local_original_observed=supported,
                           local_modulation=numerical(series.region_magnitude[i]) if supported else None,
                           local_optical_phase_degrees=numerical(np.rad2deg(series.phase[i])) if supported else None,
                           actual_along_transition_fraction=numerical(observed[i]) if supported else None,
                           actual_across_transition_fraction=numerical(off_axis[i]) if supported else None,
                           predicted_simple_response_fraction=numerical(predicted) if predicted is not None else None))
    outcome='observed temporal response' if fit['fit_converged'] else 'insufficient evidence for a common physical response fit'
    return {'physical_decision':outcome,'native_observation_box_xyxy':list(series.bounds),'native_observation_window_count':series.requested_count,
            'present_in_every_actual_optical_visit':series.native_overlapping_sites,'native_spatial_agreement':series.spatial_frame,
            'physical_stimulus_earliest_and_latest_ms':list(physical_start),'recorded_stimulus_step':level,
            'native_response_target_fraction':threshold,'native_observed_target_bracket_ms':bracket,
            'pre_reference_modulation':float(abs(reference)),'post_reference_modulation':float(abs(stop)),
            'time_response_fit':fit,'actual_native_optical_trajectory':report}


def temporal_region_report(base,companion,controls):
    fields=[base,*companion]
    series=time_series(fields,controls)
    return kinetic_model(series,controls)|{'material_id':series.visits[0].material,'all_optical_visit_count':len(series.visits)}


def compare_kinetic_regions(base,companion,controls):
    rois=array_of(controls.get('regions_xyxy'),'Original optical regions for time-response comparison',2,12)
    result=[]
    for i,region in enumerate(rois):
        outcome=temporal_region_report(base,companion,controls|{'native_bounds':region})
        result.append({'region':i+1,'native_time_response':outcome})
    tau=[row['native_time_response']['time_response_fit']['observed_tau_ms'] for row in result]
    actual=[value for value in tau if value is not None]
    return {'original_material':base.acquisition.material,'observed_intervals_count':len(result),
            'same_stimulus_compared_regions':result,'resolved_local_response_count':len(actual),
            'observed_region_time_constant_summary_ms':quantiles(actual)}
