"""Inspect nested, centered, and neighbouring charge evidence on the original grid."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy import ndimage

from .contracts import array_of, number, optional_integer, optional_number, position, require
from .geometry import circle, contiguous_segments
from .polarimetry import numerical, quantiles
from .topology import path_samples, signed_winding


@dataclass(frozen=True)
class RingEvidence:
    requested_radius: float
    path_observations: object
    signed_readout: dict
    native_mask: np.ndarray

    @property
    def closed(self):
        return self.signed_readout['decision']=='supported'

    @property
    def charge(self):
        return self.signed_readout['signed_charge']

    @property
    def native_coverage(self):
        return self.path_observations.supported.mean()

    @property
    def usable_regions(self):
        return self.signed_readout['missing_segments']

    def compact(self,pitch):
        return {'actual_radius_native_px':self.requested_radius,'radius_stage_um':self.requested_radius*pitch,
                'total_supports_requested':self.signed_readout['source_sample_count'],
                'supports_measured':self.signed_readout['supported_samples'],
                'longest_missing_arc_pixel_samples':self.signed_readout['longest_unmeasured_arc_in_samples'],
                'decision':self.signed_readout['decision'],'signed_winding':self.charge,
                'possible_signed_winding_interval':self.signed_readout['supported_charge_band'],
                'individual_missing_arcs':self.signed_readout['missing_segments'],
                'path_length_um':self.path_observations.path.length_um}


def mask_of_disk(center,radius,shape):
    yy,xx=np.indices(shape)
    x,y=center
    return (xx-x)**2+(yy-y)**2<=radius*radius


def ring_geometry(field,controls):
    w,h=field.acquisition.columns,field.acquisition.rows
    known=field.acquisition.metadata.get('centers_xy',[])
    centre=position(controls.get('center_xy',known[0] if known else [w//2,h//2]),w,h,'Native centre')
    x,y=centre
    radius=max(2,min(x,y,w-1-x,h-1-y))
    return centre,radius


def measured_radii(controls,limit):
    supplied=controls.get('radii_px')
    if supplied is None:
        upper=min(26,limit)
        lower=max(2,upper/3)
        candidates=np.linspace(lower,upper,7)
    else:
        candidates=sorted(number(item,'Requested detector radius',2,limit)
                          for item in array_of(supplied,'Observed physical radii',2,23))
    require(len(set(candidates))==len(candidates),'Choose distinct original radii.')
    return candidates


def measured_ring(field,radius,center,controls):
    n=optional_integer(controls,'sample_count',177,16,1024)
    path=circle(center,radius,n,field.acquisition.shape,field.acquisition.pitch)
    sampled=path_samples(field,path,controls.get('sampling_method','nearest'))
    result=signed_winding(field,sampled,controls)
    return RingEvidence(radius,sampled,result,mask_of_disk(center,radius,field.acquisition.shape))


def sector_dropout(field,rings,controls):
    sectors=optional_integer(controls,'native_sector_tally_count',24,4,72)
    flags=[]
    for ring in rings:
        seen=ring.path_observations.supported
        angle=(np.arange(len(seen))/len(seen))*360-180
        order=np.clip(np.floor((180+angle)*sectors/360).astype(int),0,sectors-1)
        missing=np.bincount(order,weights=(~seen).astype(int),minlength=sectors)
        counts=np.bincount(order,minlength=sectors)
        flags.append((missing,counts))
    missing,counts=map(np.sum,zip(*flags),[0,0])
    return [{'native_sector_start_degrees':360*i/sectors-180,
             'native_sector_stop_degrees':360*(i+1)/sectors-180,
             'requested_camera_touches':int(counts[i]),'source_unavailable_touches':int(missing[i]),
             'touch_coverage':float(1-missing[i]/counts[i]) if counts[i]>0 else None}
            for i in range(sectors)]


def ring_gaps(ring,controls):
    obs=ring.path_observations
    supports=obs.supported
    gaps=contiguous_segments(~supports,True)
    outputs=[]
    step=obs.path.length_um/len(supports)
    ratio=360/len(supports)
    minimum=optional_integer(controls,'minimum_report_dropout_sites',1,1,4096)
    for section in gaps:
        length=section['count']
        if length<minimum:
            continue
        minimum_angle=(section['start']*ratio-180.)
        peak_end=minimum_angle+(length-1)*ratio
        outputs.append({'native_sample_start':section['start'],'count':length,'covers_go_through_initial_point':section['wraps'],
                        'arc_extent_um':float(length*step),'first_gap_angle_degrees':minimum_angle,
                        'last_gap_angle_degrees':peak_end,
                        'original_gap_start_xy':obs.original_xy[section['start']].tolist(),
                        'original_gap_end_xy':obs.original_xy[(section['start']+length-1)%len(supports)].tolist()})
    return outputs


def annular_difference_report(inner,outer,field):
    selected_native=outer.native_mask&~inner.native_mask
    supported=selected_native&field.supported
    native_count=int(selected_native.sum())
    measured_count=int(supported.sum())
    both=inner.closed and outer.closed
    contrast=None if not both else outer.charge-inner.charge
    real=None if contrast is None else 'signed charge between these physical contours confirmed' if contrast else 'no net signed charge between these physical contours'
    return {'inner_radius_px':inner.requested_radius,'outer_radius_px':outer.requested_radius,
            'inner_axis_winding':inner.charge,'outer_axis_winding':outer.charge,
            'shell_net_charge':contrast,'native_annular_pixels':native_count,'supported_native_annular_pixels':measured_count,
            'optical_coverage_ratio':measured_count/native_count if native_count else None,
            'annular_native_coherence_amplitude':quantiles(field.magnitude[supported]),
            'observational_status':real or 'one genuine contour is not closed with qualifying photographic support'}


def stacked_rings(field,controls):
    center,radius_limit=ring_geometry(field,controls)
    options=measured_radii(controls,radius_limit)
    measured=[measured_ring(field,radius,center,controls) for radius in options]
    assert all(left.requested_radius<right.requested_radius for left,right in zip(measured,measured[1:]))
    outputs=[dict(ring.compact(field.acquisition.pitch),original_gap_regions=ring_gaps(ring,controls)) for ring in measured]
    if controls.get('show_each_contour_source_rows',False) is True:
        for output,ring in zip(outputs,measured):
            output['actual_ring_samples']=ring.signed_readout['samples']
    visible=[ring.charge for ring in measured if ring.closed]
    missing=~np.asarray([item.closed for item in measured])
    shell=[annular_difference_report(left,right,field) for left,right in zip(measured,measured[1:])]
    return {'original_sha256':field.acquisition.fingerprint,'original_polar_centre_xy':center,
            'direction_phase_harmonic':field.harmonic,'ordered_measured_radius_count':len(measured),
            'independently_closed_radius_count':len(visible),
            'common_support_regions_with_missing_circles':contiguous_segments(missing),
            'physical_contour_regions':outputs,'neighbouring_native_shell_differences':shell,
            'joint_native_angular_dropout':sector_dropout(field,measured,controls)}


def trace_centres(field,controls):
    positions=array_of(controls.get('native_centres_xy'),'Observed director anomaly coordinates',1,24)
    diameter=optional_number(controls,'common_probe_radius_px',12,2,100)
    expected=controls.get('expected_charges')
    if expected is not None:
        expected=array_of(expected,'Independent defect classifications',len(positions),len(positions))
        require(all(item is None or number(item,'Physical signed charge',-10,10)*2%1==0 for item in expected),
                'Expected physical charges must lie on the half-integer teaching grid.')
    outputs=[]
    for idx,xy in enumerate(positions):
        center=position(xy,field.acquisition.columns,field.acquisition.rows,'Marked native defect coordinate')
        measured=measured_ring(field,diameter,center,controls)
        output=measured.compact(field.acquisition.pitch)
        outcome=None
        expected_charge=None if expected is None else expected[idx]
        if expected_charge is not None and measured.closed:
            outcome=expected_charge==measured.charge
        elif expected_charge is not None:
            outcome='missing original path closure'
        outputs.append(dict(output,actual_nominal_defect_center_xy=center,comparison_against_known_charge=outcome,
                            native_known_charge_hint=expected_charge,original_gap_regions=ring_gaps(measured,controls)))
    minimum_true_distance=optional_number(controls,'minimum_defect_centres_separation_um',0,0,1e5)
    if minimum_true_distance>0:
        for i in range(len(outputs)):
            for j in range(i+1,len(outputs)):
                first,second=np.asarray(positions[i]),np.asarray(positions[j])
                projected=np.linalg.norm(first-second)*field.acquisition.pitch
                if projected<minimum_true_distance:
                    outputs[i].setdefault('too_near_native_centres',[]).append(j+1)
                    outputs[j].setdefault('too_near_native_centres',[]).append(i+1)
    return {'original_source_sha256':field.acquisition.fingerprint,'native_marked_centre_count':len(outputs),
            'independently_quantified_near_centre_count':sum(row['signed_winding'] is not None for row in outputs),
            'source_probe_radius_um':diameter*field.acquisition.pitch,'qualified_centre_metrics':outputs}


def partition_regions(field, controls):
    centre,radius_limit=ring_geometry(field,controls)
    r0=optional_number(controls,'minimum_ring_native_radius_px',3.,1,radius_limit)
    r1=optional_number(controls,'maximum_ring_native_radius_px',min(25,radius_limit),r0,radius_limit)
    x,y=centre
    inner=mask_of_disk(centre,r0,field.acquisition.shape)
    outer=mask_of_disk(centre,r1,field.acquisition.shape)
    eligible=outer&~inner
    native=eligible&field.supported
    yy,xx=np.indices(field.acquisition.shape)
    radial=np.arctan2(y-yy,xx-x)
    phases=np.angle(field.direction)
    harmonic=field.harmonic
    limit=optional_number(controls,'minimum_radial_selectivity',.6,.02,.99)
    aligned=np.cos(phases-2*harmonic*radial)
    radial_classes=np.zeros(field.acquisition.shape,dtype=np.uint8)
    radial_classes[native&(aligned>=limit)]=1
    radial_classes[native&(aligned<=-limit)]=2
    radial_classes[native&(np.abs(aligned)<limit)]=3
    names={0:'unobserved original support',1:'in-phase local radius',2:'out-of-phase local radius',3:'intermediate orientation'}
    reports=[]
    for key,name in names.items():
        groups=eligible&(radial_classes==key)
        labels,n=ndimage.label(groups)
        sectors=[]
        for idx in range(1,min(n+1,121)):
            group=labels==idx
            y_values,x_values=np.where(group)
            if len(y_values)<2:
                continue
            sectors.append({'actual_detector_pixels':len(y_values),'native_xy':[float(x_values.mean()),float(y_values.mean())],
                            'actual_box_xyxy':[int(x_values.min()),int(y_values.min()),int(x_values.max())+1,int(y_values.max())+1]})
        reports.append({'condition':name,'native_grid_samples':int(groups.sum()),'evidence_clusters':n,
                        'complete_sample_shape_summary':sorted(sectors,key=lambda row:row['actual_detector_pixels'],reverse=True)})
    return {'original_optical_sha256':field.acquisition.fingerprint,'material_centre_original_xy':centre,
            'original_angular_harmonic':harmonic,'inner_edge_original_radius_px':r0,'outer_edge_original_radius_px':r1,
            'radial_phase_alignment_condition':limit,'original_supported_area_count':int(native.sum()),
            'available_radial_signal_samples':quantiles(aligned[native]),'native_orientation_partition_categories':reports}
