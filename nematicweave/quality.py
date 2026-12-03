"""Separate detector failures, coverage conflicts and actual image saturation."""

from __future__ import annotations

from collections import Counter

import numpy as np
from scipy import ndimage

from .contracts import array_of, box, optional_integer, optional_number, require
from .polarimetry import REASON_CODES, design_matrix, numerical, quantiles


def intersect_mask(field, controls):
    rows,cols=field.acquisition.shape
    x0,y0,x1,y1=box(controls.get('native_bounds',[0,0,cols,rows]),cols,rows,'Native quality region')
    return x0,y0,x1,y1,np.s_[y0:y1,x0:x1]


def count_by_code(grid, table):
    groups,counts=np.unique(grid,return_counts=True)
    return [{'reason':table[int(key)],'detector_category':int(key),'native_count':int(amount)}
            for key,amount in zip(groups,counts)]


def contiguous_quality_issues(grid, required, offset, count_cap):
    mapping=[]
    for key,description in required.items():
        labels, amount=ndimage.label(grid==key,structure=np.ones((3,3),dtype=bool))
        patches=[]
        for idx, region in enumerate(ndimage.find_objects(labels),1):
            y,x=region
            subset=labels[y,x]==idx
            local_count=int(subset.sum())
            xl,yl=x.start+offset[0],y.start+offset[1]
            xr,yr=x.stop+offset[0],y.stop+offset[1]
            touches=xl==offset[0] or yl==offset[1] or xr-offset[0]==grid.shape[1] or yr-offset[1]==grid.shape[0]
            py,px=np.where(subset)
            patches.append({'visible_region_count':local_count,'actual_box_xyxy':[xl,yl,xr,yr],
                            'current_centroid_native_xy':[float(px.mean()+xl),float(py.mean()+yl)],
                            'reaches_analysis_edge':touches})
        patches.sort(key=lambda item:item['visible_region_count'],reverse=True)
        mapping.append({'category':description,'label_code':key,'located_native_components':int(amount),
                        'largest_independent_regions':patches[:count_cap], 'separate_omitted_component_count':max(0,amount-count_cap)})
    return mapping


def analyzer_dropout(field, cuts):
    exposures=[]
    for item in field.planes:
        native=item.covered[cuts]
        corrected=item.support[cuts]
        maxed=item.clipped[cuts]
        span=(item.flat-item.dark)[cuts]
        exposures.append({'original_exposure':item.identity,'measured_angle_deg':item.angle,
                          'sensor_admitted_originals':int(native.sum()),'native_clipped_count':int((maxed&native).sum()),
                          'camera_reference_failure_count':int((~corrected&~maxed&native).sum()),
                          'calibrated_detector_fraction':int(corrected.sum())/corrected.size,
                          'native_reference_span_adu':quantiles(span[native])})
    return exposures


def actual_design_strata(field, cuts, cap):
    choices=field.source_lanes[cuts]
    values,counts=np.unique(choices,return_counts=True)
    included=np.argsort(-counts)[:cap]
    result=[]
    mapbed=design_matrix([item.angle for item in field.planes],field.harmonic)
    for index in included:
        value,count=values[index],counts[index]
        rows=[i for i in range(len(field.planes)) if int(value)&(1<<i)]
        rank=0 if not rows else int(np.linalg.matrix_rank(mapbed[rows]))
        condition=numerical(np.linalg.cond(mapbed[rows])) if rank==3 else None
        result.append({'actual_state_ids':[field.planes[i].identity for i in rows],
                       'physical_rank':rank,'recorded_camera_sites':int(count), 'design_condition':condition})
    return result,int(counts[np.argsort(-counts)[cap:]].sum())


def native_quality_report(field,controls):
    x0,y0,x1,y1,cuts=intersect_mask(field,controls)
    visible=field.status[cuts]
    compared=field.supported[cuts]
    detail=max(1,optional_integer(controls,'maximum_quality_component_records',12,1,60))
    stratas,unlisted=actual_design_strata(field,cuts,detail)
    failures=contiguous_quality_issues(visible,{k:value for k,value in REASON_CODES.items() if k},(x0,y0),detail)
    return {'native_original_sha256':field.acquisition.fingerprint,'detector_window_native_xyxy':[x0,y0,x1,y1],
            'entire_window_native_sample_count':int(visible.size),'original_certified_angular_pixels':int(compared.sum()),
            'recorded_original_degree_quality':count_by_code(visible,REASON_CODES),
            'original_exposure_loss_separation':analyzer_dropout(field,cuts),
            'actual_independent_exposure_masks':stratas,'sites_with_other_native_exposure_combinations':unlisted,
            'native_quality_failure_components':failures,'largest_actual_fit_residual':numerical(np.nanmax(field.residual[cuts]))
            if np.isfinite(field.residual[cuts]).any() else None}


def paired_quality(reference,returning,controls):
    a,b=reference.acquisition,returning.acquisition
    require(a.fingerprint!=b.fingerprint,'An independent detector quality return cannot repeat the same archive.')
    require(a.material==b.material and a.shape==b.shape and np.isclose(a.pitch,b.pitch),
            'Both actual visits must refer to one registered original plane.')
    minimum_fraction=optional_number(controls,'minimum_retained_reference_support',.9,.01,1)
    x0,y0,x1,y1,cuts=intersect_mask(reference,controls)
    src=reference.supported[cuts]
    dst=returning.supported[cuts]
    layout=(src.astype(np.uint8)*2+dst.astype(np.uint8))
    counts=Counter(layout.ravel().tolist())
    audit={0:'neither visit admits native measurement',1:'support newly seen in the return',
           2:'qualifying reference support lost this visit',3:'actual support retained'}
    total=counts[2]+counts[3]
    retained=None if total==0 else counts[3]/total
    validity='pending original reference support' if retained is None else 'physical detector support preserved' if retained>=minimum_fraction else 'recorded support loss exceeds limit'
    return {'native_reference_sha256':a.fingerprint,'independent_return_sha256':b.fingerprint,
            'selected_reference_window_xyxy':[x0,y0,x1,y1],'native_return_quality_disposition':validity,
            'same_position_retained_ratio':retained,'required_retention':minimum_fraction,
            'jointly_measured_source_fraction_and_growth':count_by_code(layout,audit),
            'lost_or_appearing_camera_regions':contiguous_quality_issues(layout,{1:audit[1],2:audit[2]},(x0,y0),10)}


def cutoff_matrix(controls,count):
    limits=controls.get('axis_signal_floor_sweep',[.006,.012,.020,.04,.075])
    selected=[float(value) for value in array_of(limits,'Measured optic-axis signal floors',2,28)]
    require(all(np.isfinite(value) and .00001<=value<=.8 for value in selected),'Choose a finite modulation floor for each camera scenario.')
    require(len(set(selected))==len(selected),'Compare each native signal floor once.')
    return sorted(selected)


def threshold_sweep(field,controls):
    x0,y0,x1,y1,cuts=intersect_mask(field,controls)
    nonexclusive=field.status[cuts]
    eligible=np.isin(nonexclusive,(0,4,5))&np.isfinite(field.phase_error[cuts])
    magnitude=field.magnitude[cuts]
    actual_phase_error=np.rad2deg(field.phase_error[cuts])
    largest=optional_number(controls,'maximum_accumulated_camera_uncertainty_deg',12.,.1,89)
    min_share=optional_number(controls,'minimum_reported_detectable_area_fraction',.9,.01,1)
    total=int(eligible.sum())
    result=[]
    chosen=None
    angular=field.axial_radians[cuts]
    for cutoff in cutoff_matrix(controls,total):
        admitted=eligible&(magnitude>=cutoff)&(actual_phase_error<=largest)
        count=int(admitted.sum())
        status='eligible quantifiable physical field' if total and count/total>=min_share else 'conservative coverage below current limit'
        degree=np.rad2deg(angular[admitted])
        result.append({'axis_modulation_fraction_floor':cutoff,'certified_native_image_sites':count,
                       'fraction_of_angular_eligible_totals':count/total if total else None,
                       'measured_director_equivalence_degrees':quantiles(degree),
                       'native_phase_uncertainty_degrees':quantiles(actual_phase_error[admitted]),
                       'physical_support_disposition':status})
        if chosen is None and status.startswith('eligible'):
            chosen=cutoff
    return {'camera_original_sha256':field.acquisition.fingerprint,'actual_detector_sweep_bounds_xyxy':[x0,y0,x1,y1],
            'native_coordinate_eligible_count':total,'expected_detector_area_fraction':min_share,
            'maximum_original_optical_error_degrees':largest,'first_tested_floor_with_requested_support':chosen,
            'actual_exposure_comparison_rows':result}
