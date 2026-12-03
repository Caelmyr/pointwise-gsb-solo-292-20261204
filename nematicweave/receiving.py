"""Inspect explicit detector supports during a fresh native orientation comparison."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .contracts import array_of, box, number, optional_integer, optional_number, require, text
from .polarimetry import numerical, quantiles


def matching_cameras(base,current):
    a=base.acquisition
    b=current.acquisition
    require(a.fingerprint!=b.fingerprint,'Use another original for a fresh detector comparison.')
    require(a.material==b.material,'Fresh comparison must observe the same identified material.')
    require(a.shape==b.shape and np.isclose(a.pitch,b.pitch),
            'The current microscope original must share a previously verified registered grid.')
    require(base.harmonic==current.harmonic,'Match independent camera acquisition conventions.')
    return a,b


def scoped_delta_planes(reference,current,controls):
    base,returning=matching_cameras(reference,current)
    values=reference.direction* np.conj(current.direction)
    response=np.abs(np.angle(values))
    harmonic=2*reference.harmonic
    original_width=base.columns
    original_height=base.rows
    x0,y0,x1,y1=box(controls.get('native_bounds',[0,0,original_width,original_height]),
                     original_width, original_height, 'Native reception window')
    selected=np.s_[y0:y1,x0:x1]
    ref=reference.supported[selected]
    next_state=current.supported[selected]
    qualified=ref&next_state
    measured=np.rad2deg(response[selected])/harmonic
    uncer=np.rad2deg(reference.phase_error[selected]+current.phase_error[selected])/harmonic
    ceiling=180./harmonic
    lo=np.maximum(0,measured-uncer)
    hi=np.minimum(ceiling,measured+uncer)
    return qualified,ref,next_state,measured,lo,hi,(x0,y0,x1,y1)


def connected_reasons(image, marks, min_size, max_regions, actual_origin):
    entries=[]
    for name,mask in marks.items():
        count=int(mask.sum())
        labels,n=ndimage.label(mask,structure=np.ones((3,3),dtype=bool))
        regions=[]
        for index,location in enumerate(ndimage.find_objects(labels),1):
            sy,sx=location
            member=labels[sy,sx]==index
            retained=int(member.sum())
            if retained<min_size:
                continue
            view=image[sy,sx][member]
            yr,xr=np.where(member)
            xx,yy=actual_origin
            regions.append({'native_bounds_xyxy':[xx+sx.start,yy+sy.start,xx+sx.stop,yy+sy.stop],
                            'native_pixels':retained,'centre_of_native_support_xy':[float(xx+sx.start+xr.mean()),float(yy+sy.start+yr.mean())],
                            'observed_difference_range':quantiles(view)})
        regions.sort(key=lambda row:row['native_pixels'],reverse=True)
        entries.append({'observed_region_status':name,'measured_native_count':count,'all_components':int(n),
                        'retained_original_regions':regions[:max_regions],
                        'other_filtered_component_count':max(0,n-min(max_regions,len(regions)))})
    return entries


def marker_review(reference,current,requested,limits,controls):
    coords,stamp=requested
    name=text(requested[1],'Independent receiver note',100)
    local=controls.get('individual_tolerance_deg',limits)
    local=number(local,'Actual allowed difference',.1,89.9)
    value=box(coords,reference.acquisition.columns,reference.acquisition.rows,'Original witness box')
    paired,first,upper,reading,lo,hi,edge=scoped_delta_planes(reference,current,controls|{'native_bounds':list(value)})
    accepted=paired&(hi<=local)
    rejected=paired&(lo>local)
    unclear=paired&~accepted&~rejected
    raw_status=None
    if rejected.any():
        raw_status='true local axis difference beyond tolerance'
    elif accepted.all():
        raw_status='independently retained actual axis'
    else:
        raw_status='pending evidence in the named receiver region'
    return {'current_receiver_observation_name':name,'status':raw_status,'same_optical_axes_support_limit_degrees':local,
            'actual_native_receiver_xyxy':list(edge),'reference_available':int(first.sum()),'fresh_original_available':int(upper.sum()),
            'both_optical_visits_qualified':int(paired.sum()),'measured_gaps_with_both_outcomes_possible':int(unclear.sum()),
            'signed_axis_error_summary_degrees':quantiles(reading[paired]),
            'widest_held_axis_interval_degrees':numerical(np.max((hi-lo)[paired])) if paired.any() else None}


def compare_qualified_receipt(reference,current,controls):
    known,today=matching_cameras(reference,current)
    bound=optional_number(controls,'actual_comparison_axis_limit_deg',8.,.01,89.)
    log,old,new,values,start,end,scope=scoped_delta_planes(reference,current,controls)
    accepts=log&(end<=bound)
    rejects=log&(start>bound)
    underdetermined=log&~accepts&~rejects
    no_current=old&~new
    no_reference=~old&new
    min_size=optional_integer(controls,'minimum_connected_comparison_area',3,1,1024)
    max_groups=optional_integer(controls,'maximum_comparison_site_groups',12,1,100)
    overlay={'supported comparison':accepts,'certified axis changes':rejects,
             'native uncertainty still spans the comparison boundary':underdetermined,
             'current camera absence':no_current,'reference camera absence':no_reference}
    named=array_of(controls.get('native_receiver_boxes',[]),'Named independent reception regions',0,48)
    rows=[marker_review(reference,current,raw,bound,controls) for raw in named]
    return {'reference_original_archive_sha256':known.fingerprint,'independent_actual_return_archive_sha256':today.fingerprint,
            'native_detector_box_xyxy':list(scope),'real_measured_comparison_angular_limit_degrees':bound,
            'jointly_verified_native_material_samples':int(log.sum()),'rejected_against_original_axis_count':int(rejects.sum()),
            'pending_axis_candidates_count':int(underdetermined.sum()),'overlap_with_measured_current_axis_count':int(accepts.sum()),
            'current_optic_observation_clusters':connected_reasons(values,overlay,min_size,max_groups,scope[:2]),
            'individually_named_original_receipts':rows}
