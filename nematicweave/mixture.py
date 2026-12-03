"""Detect independently populated orientation domains in a measured native region."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label
from scipy.optimize import linear_sum_assignment

from .contracts import choice, optional_integer, optional_number, require
from .domains import region_support
from .geometry import circular_error
from .polarimetry import quantiles


@dataclass(frozen=True)
class CircularMixture:
    centers: np.ndarray
    population: np.ndarray
    residual: np.ndarray
    objective: float
    valid: bool


def angular_distance(phase, centers):
    return np.abs(np.angle(np.exp(1j*(phase[:,None]-centers[None,:]))))


def initial_centers(phase, weight, bins, group_count):
    axis=(-np.pi, np.pi)
    w,edges=np.histogram(phase,bins=bins,range=axis,weights=weight)
    offsets=(edges[1:]+edges[:-1])*.5
    start=int(np.argmax(w))
    selected=[offsets[start]]
    muted=weight.copy()
    while len(selected)<group_count:
        far=np.min(angular_distance(phase,np.array(selected)),axis=1)
        distribution,_=np.histogram(phase,bins=bins,range=axis,weights=muted*far*far)
        choice=int(np.argmax(distribution))
        selected.append(offsets[choice])
    return np.asarray(selected)


def tangent_mean(angles,weights):
    sums=np.sum(np.exp(1j*angles)*weights)
    return float(np.angle(sums)),float(np.abs(sums)/np.sum(weights))


def solve_mixture(phase, weights, k, controls):
    bins=optional_integer(controls,'seed_angle_divisions',36,14,240)
    count=optional_integer(controls,'maximum_refinement_steps',40,5,70)
    centering=initial_centers(phase,weights,bins,k)
    population=np.zeros(len(phase),dtype=int)
    finished=False
    for _ in range(count):
        fixed=np.argmin(angular_distance(phase,centering),axis=1)
        if np.unique(fixed).size<k:
            break
        rotated=[]
        for index in range(k):
            found=fixed==index
            angle,coherence=tangent_mean(phase[found],weights[found])
            rotated.append(angle)
        offset=np.abs(np.angle(np.exp(1j*(np.asarray(rotated)-centering))))
        population=fixed
        centering=np.asarray(rotated)
        finished=bool(offset.max()<1e-7)
        if finished:
            break
    residual=np.abs(np.angle(np.exp(1j*(phase-centering[population]))))
    norm=float(np.average(residual**2,weights=weights))
    return CircularMixture(centering,population,residual,norm,finished)


def qualify_components(best, weights, controls):
    total=weights.sum()
    span=optional_number(controls,'minimum_independent_group_separation_deg',12,1.0,88)
    relative=optional_number(controls,'minimum_observed_group_weight',.13,.02,.5)
    groups=len(best.centers)
    ratios=[float(weights[best.population==k].sum()/total) for k in range(groups)]
    if min(ratios)<relative:
        return False,'a regional orientation class lacks independent optical population',ratios
    sample_phase=best.centers
    periods=np.rad2deg(np.angle(np.exp(1j*(sample_phase[:,None]-sample_phase[None,:]))))
    real=np.abs(periods[np.triu_indices(groups,k=1)])
    harmonic=controls.get('_actual_material_harmonic',2)
    if groups>1 and np.any(real/(2*harmonic)<span):
        return False,'candidate classes are not separated on the actual orientation circle',ratios
    return True,'independently populated original orientation classes',ratios


def bin_facts(field, region, data, raw_phase, weights, index, baseline_weight, component_cap):
    picked=data.population==index
    native_selected=np.zeros_like(region)
    native_selected[region]=picked
    coordinates=np.argwhere(native_selected)
    weights=weights[picked]
    phases=raw_phase[picked]
    angle=data.centers[index]
    corrected=2*field.harmonic
    code,count=label(native_selected,structure=np.ones((3,3),dtype=bool))
    number=Counter(code[native_selected].tolist())
    zones=[]
    for marker, amount in number.most_common(component_cap):
        y,x=np.where(code==marker)
        zones.append({'original_detector_area_count':amount,'native_original_centroid_xy':[float(x.mean()),float(y.mean())],
                      'original_box_xyxy':[int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1]})
    mean,coherence=tangent_mean(phases,weights)
    return {'component_id':index+1,'axis_as_really_supported_deg':float(np.rad2deg(angle)/corrected),
            'camera_common_axis_period_deg':180/field.harmonic,'native_support_of_orientation_class':int(picked.sum()),
            'original_region_weight_fraction':baseline_weight,'native_orientation_coherence':coherence,
            'native_reference_optical_phase_mean_deg':float(np.rad2deg(mean)),
            'original_axis_abs_residual_deg':quantiles(np.rad2deg(data.residual[picked])/corrected),
            'recorded_grid_components':int(count),'qualified_native_high_support_regions':zones,
            'recorded_region_centre_xy':[float(coordinates[:,1].mean()),float(coordinates[:,0].mean())]}


def orientation_mixture(field, controls):
    requested,geometry=region_support(field,controls)
    actual=requested&field.supported
    count=int(actual.sum())
    require(count>=12,'The selected region must contain at least 12 supported camera positions.')
    magnitude=field.magnitude[actual]
    phase=np.angle(field.direction[actual])
    weight_mode=choice(controls.get('orientation_population_weight','area'),('area','modulation'),'Orientation population weight')
    weights=np.ones_like(magnitude) if weight_mode=='area' else magnitude
    cap=optional_integer(controls,'maximum_orientation_classes',3,1,4)
    minimum=optional_number(controls,'minimum_residual_variance_reduction',.22,.001,.93)
    options=[]
    current=None
    for k in range(1,cap+1):
        candidate=solve_mixture(phase,weights,k,controls)
        accepted,reason,ranges=qualify_components(candidate,weights,controls|{'_actual_material_harmonic':field.harmonic})
        improvement=1.0 if current is None else 1-candidate.objective/max(current.objective,1e-12)
        employed=candidate.valid and accepted and improvement>=minimum
        if employed:
            current=candidate
        options.append({'physical_orientation_class_count':k,'weight_retained_per_class':ranges,
                        'mean_square_radian_model_error':candidate.objective,'actual_incremental_error_reduction':improvement,
                        'support_of_joint_model':candidate.valid and accepted,'used_for_intermediate_view':employed,'orientation_fact':reason})
    require(current is not None,'The measured region cannot support a single coherent native-class fit.')
    counts=[float(weights[current.population==q].sum()/weights.sum()) for q in range(len(current.centers))]
    detail=optional_integer(controls,'maximum_orientation_component_regions',6,1,30)
    components=[bin_facts(field,actual,current,phase,weights,i,counts[i],detail) for i in range(len(current.centers))]
    return {'original_material_sha256':field.acquisition.fingerprint,'original_native_region':geometry,
            'fit_native_region_count':count,'requested_native_region_count':int(requested.sum()),
            'measured_orientation_class_count':len(components),'camera_area_or_modulation_weight':weight_mode,
            'additional_classes_need_variance_reduction':minimum,'tested_observed_class_models':options,
            'actual_native_orientation_populations':components}


def orientation_repeat(reference,current,controls):
    require(reference.acquisition.material==current.acquisition.material and reference.acquisition.shape==current.acquisition.shape and
            np.isclose(reference.acquisition.pitch,current.acquisition.pitch),'Use the same material and originally registered detector geometry.')
    require(reference.harmonic==current.harmonic and reference.acquisition.fingerprint!=current.acquisition.fingerprint,
            'Read each independent native visit using the same physical measurement family.')
    a,b=orientation_mixture(reference,controls),orientation_mixture(current,controls)
    left=a['actual_native_orientation_populations'];right=b['actual_native_orientation_populations']
    period=180/reference.harmonic
    angles_a=np.array([item['axis_as_really_supported_deg'] for item in left]); angles_b=np.array([item['axis_as_really_supported_deg'] for item in right])
    pair=circular_error(angles_a[:,None],angles_b[None,:],period)
    rows,cols=linear_sum_assignment(pair)
    cutoff=optional_number(controls,'max_population_axis_difference_deg',18,.1,82)
    matched=[]
    for i,j in zip(rows,cols):
        distance=float(pair[i,j])
        if distance>cutoff:
            continue
        old=left[i];new=right[j]
        loss=float(new['original_region_weight_fraction']-old['original_region_weight_fraction'])
        matched.append({'reference_region_class':old['component_id'],'same_class_this_return':new['component_id'],
                        'real_axis_difference_deg':distance,'measured_shift_in_original_fraction':loss,
                        'original_support_count_change':new['native_support_of_orientation_class']-old['native_support_of_orientation_class']})
    return {'first_native_original_sha256':reference.acquisition.fingerprint,'seen_return_original_sha256':current.acquisition.fingerprint,
            'actual_maximum_class_axis_change_deg':cutoff,'matched_optical_populations':matched,
            'initial_orientation_classes':a,'current_observed_orientation_classes':b}
