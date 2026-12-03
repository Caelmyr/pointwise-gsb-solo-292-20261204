"""Read physical director distortions from independently supported adjacent native samples."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .contracts import (array_of, box, optional_integer, optional_number,
                        require)
from .geometry import contiguous_segments
from .polarimetry import numerical, quantiles
from .topology import chosen_path, path_samples


@dataclass(frozen=True)
class Gradient:
    horizontal: np.ndarray
    vertical: np.ndarray
    horizontal_error: np.ndarray
    vertical_error: np.ndarray
    valid: np.ndarray
    wrap_risk: np.ndarray
    limited: np.ndarray
    edge_supported: np.ndarray
    index_stride: int

    @property
    def total(self):
        return np.hypot(self.horizontal, self.vertical)

    @property
    def uncertainty(self):
        return np.hypot(self.horizontal_error,self.vertical_error)


@dataclass(frozen=True)
class Distortion:
    bend: np.ndarray
    splay: np.ndarray
    modulation_gradient: np.ndarray
    native_error: np.ndarray
    direction_valid: np.ndarray
    comparable_bend_splay: bool

    @property
    def strain_intensity(self):
        return np.hypot(self.splay,self.bend)


def near_edges(field,spacing):
    height,width=field.acquisition.shape
    require(height>2*spacing and width>2*spacing,'The original is too small for the actual derivative stencil.')
    middle=(slice(spacing,height-spacing),slice(spacing,width-spacing))
    left=(slice(spacing,height-spacing),slice(None,width-2*spacing))
    right=(slice(spacing,height-spacing),slice(2*spacing,None))
    below=(slice(2*spacing,None),slice(spacing,width-spacing))
    above=(slice(None,height-2*spacing),slice(spacing,width-spacing))
    angle=field.direction
    return middle,[(middle,left,angle[middle]*np.conj(angle[left])),(right,middle,angle[right]*np.conj(angle[middle])),
                   (middle,below,angle[middle]*np.conj(angle[below])),(above,middle,angle[above]*np.conj(angle[middle]))]


def gradient_field(field,controls):
    radius=optional_integer(controls,'derivative_radius_px',1,1,16)
    limit=np.deg2rad(optional_number(controls,'maximum_optical_native_turn_degrees',132,5,179.9))
    mask,edges=near_edges(field,radius)
    angle=[];errors=[];support=[]
    for first,last,pair in edges:
        arg=np.angle(pair)
        uncertainty=field.phase_error[first]+field.phase_error[last]
        physical=field.supported[first]&field.supported[last]
        angle.append(arg);errors.append(uncertainty);support.append(physical)
    phase=np.array(angle)
    spread=np.array(errors)
    observed=np.array(support).all(axis=0)
    wrap=np.any(np.abs(phase)+spread>=np.pi,axis=0)
    limited=np.any(np.abs(phase)+spread>limit,axis=0)
    valid_region=observed&~wrap&~limited
    normal=4*radius*field.harmonic*field.acquisition.pitch
    shape=field.acquisition.shape
    h,v,he,ve=[np.full(shape,np.nan) for _ in range(4)]
    valid,wrapped,cutoff,present=[np.zeros(shape,dtype=bool) for _ in range(4)]
    h[mask]=np.where(valid_region,(phase[0]+phase[1])/normal,np.nan)
    v[mask]=np.where(valid_region,(phase[2]+phase[3])/normal,np.nan)
    he[mask]=np.where(valid_region,(spread[0]+spread[1])/normal,np.nan)
    ve[mask]=np.where(valid_region,(spread[2]+spread[3])/normal,np.nan)
    valid[mask]=valid_region;wrapped[mask]=wrap&observed;cutoff[mask]=limited&observed;present[mask]=observed
    return Gradient(h,v,he,ve,valid,wrapped,cutoff,present,radius)


def raw_modulation_gradient(field, radius, valid):
    height,width=field.acquisition.shape
    shape=field.acquisition.shape
    pitch=field.acquisition.pitch
    inner=(slice(radius,height-radius),slice(radius,width-radius))
    val=field.magnitude
    dx=(val[radius:height-radius,2*radius:]-val[radius:height-radius,:width-2*radius])/(2*radius*pitch)
    dy=(val[:height-2*radius,radius:width-radius]-val[2*radius:,radius:width-radius])/(2*radius*pitch)
    combined=np.full(shape,np.nan)
    combined[inner]=np.where(valid[inner],np.hypot(dx,dy),np.nan)
    return combined


def distortion_field(field, gradient):
    theta=field.axial_radians
    valid=gradient.valid & field.supported
    u,v=np.cos(theta),np.sin(theta)
    bend=np.where(valid, np.abs(u*gradient.horizontal+v*gradient.vertical),np.nan)
    splay=np.where(valid,np.abs(u*gradient.vertical-v*gradient.horizontal),np.nan)
    amp=raw_modulation_gradient(field,gradient.index_stride,valid)
    separation=field.harmonic==1
    return Distortion(bend,splay,amp,gradient.uncertainty,valid,separation)


def native_subset(field,controls):
    rows,cols=field.acquisition.shape
    x0,y0,x1,y1=box(controls.get('native_bounds',[0,0,cols,rows]),cols,rows,'Original physical derivative region')
    mask=np.zeros((rows,cols),dtype=bool)
    mask[y0:y1,x0:x1]=True
    return mask,[x0,y0,x1,y1]


def peak_zones(array, eligible, threshold, pitch):
    binary=eligible&(array>=threshold)
    labels,found=ndimage.label(binary, structure=np.ones((3,3),dtype=bool))
    if found>4000:
        return [],int(binary.sum()),True
    zones=[]
    for index,area in enumerate(ndimage.find_objects(labels),1):
        ys,xs=area
        brought=labels[ys,xs]==index
        label_data=array[ys,xs]
        count=int(brought.sum())
        if count<2:
            continue
        best=int(np.argmax(np.where(brought,label_data,-1)))
        y,x=np.unravel_index(best,brought.shape)
        corner_x,corner_y=xs.start+x,ys.start+y
        max_value=float(label_data[y,x])
        zones.append({'native_region_xyxy':[xs.start,ys.start,xs.stop,ys.stop],
                      'measured_native_pixels':count,'peak_at_original_xy':[int(corner_x),int(corner_y)],
                      'peak_at_physical_um':[corner_x*pitch,corner_y*pitch],
                      'peak_actual_angular_gradient_rad_um':max_value})
    return sorted(zones,key=lambda item:item['peak_actual_angular_gradient_rad_um'],reverse=True)[:50],int(binary.sum()),False


def deformation_report(field,controls):
    gradient=gradient_field(field,controls)
    distortion=distortion_field(field,gradient)
    native,geometry=native_subset(field,controls)
    eligible=distortion.direction_valid&native
    limit=optional_number(controls,'high_gradient_rad_per_um',.038,1e-4,4)
    zones,marked,suppressed=peak_zones(distortion.strain_intensity,eligible,limit,field.acquisition.pitch)
    phase='resolved signed director' if distortion.comparable_bend_splay else 'crossed director modulo orthogonal direction'
    if distortion.comparable_bend_splay:
        bend=quantiles(distortion.bend[eligible]);splay=quantiles(distortion.splay[eligible]);
        bend_or_splay=None
    else:
        bend=None;splay=None
        bend_or_splay={'lower_distortion_component_rad_per_um':quantiles(np.minimum(distortion.bend,distortion.splay)[eligible]),
                       'upper_distortion_component_rad_per_um':quantiles(np.maximum(distortion.bend,distortion.splay)[eligible])}
    return {'actual_original_sha256':field.acquisition.fingerprint,'native_derivative_measurement_area_xyxy':geometry,
            'phase_axis_model':phase,'stencil_radius_original_px':gradient.index_stride,
            'retained_native_derivative_count':int(eligible.sum()),'unsupported_needed_native_neighbors':int(np.count_nonzero(native&~gradient.edge_supported)),
            'native_wrap_risk_sites':int(np.count_nonzero(native&gradient.wrap_risk)),
            'physical_adjacent_change_too_large_sites':int(np.count_nonzero(native&gradient.limited)),
            'screen_threshold_rad_per_um':limit,'native_high_distortion_points':marked,'native_candidate_clusters':zones,
            'candidate_cluster_count_exceeds_detail_limit':suppressed,
            'physical_splay_component_rad_per_um':splay,'physical_bend_component_rad_per_um':bend,
            'crossed_axis_unordered_distortion_components':bend_or_splay,
            'native_total_distortion_rad_per_um':quantiles(distortion.strain_intensity[eligible]),
            'noise_envelope_rad_per_um':quantiles(distortion.native_error[eligible]),
            'normalized_optical_modulation_gradient_per_um':quantiles(distortion.modulation_gradient[eligible])}


def distortion_line(field, controls):
    gradient=gradient_field(field,controls)
    terms=distortion_field(field,gradient)
    trace=chosen_path(field,controls,closed=False)
    path=path_samples(field,trace,'nearest')
    output=[]
    seen=[]
    distance=np.r_[0,np.cumsum(trace.arcs)]*trace.physical_pitch
    for i,(x,y) in enumerate(path.original_xy):
        accepted=bool(terms.direction_valid[y,x])
        seen.append(accepted)
        row={'native_original_xy':[int(x),int(y)],'path_distance_um':float(distance[i]),'support':accepted}
        if accepted:
            if field.harmonic==1:
                row.update(splay_rad_um=numerical(terms.splay[y,x]),bend_rad_um=numerical(terms.bend[y,x]))
            else:
                row.update(undetermined_splay_bend_pair_rad_um=sorted([numerical(terms.splay[y,x]),numerical(terms.bend[y,x])]))
            row.update(combined_distortion_rad_um=numerical(terms.strain_intensity[y,x]),
                       axis_noise_envelope_rad_um=numerical(terms.native_error[y,x]))
        output.append(row)
    return {'native_source_sha256':field.acquisition.fingerprint,'native_original_line':trace.public(),
            'supported_stencil_samples':int(np.count_nonzero(seen)),
            'missing_derivative_parts':contiguous_segments(~np.asarray(seen)),
            'actual_distortion_sample_rows':output}


def compare_derivatives(reference,returning,controls):
    require(reference.acquisition.material==returning.acquisition.material and reference.acquisition.shape==returning.acquisition.shape,
            'Compare calibrated visits of the same physical original on equal native grids.')
    require(reference.harmonic==returning.harmonic and np.isclose(reference.acquisition.pitch,returning.acquisition.pitch),
            'Compare independently calibrated optical model and spatial pitch.')
    require(reference.acquisition.fingerprint!=returning.acquisition.fingerprint,'Use an independent return.')
    a=gradient_field(reference,controls)
    b=gradient_field(returning,controls)
    region,base=native_subset(reference,controls)
    comparable=a.valid&b.valid&region
    initial=a.total[comparable]
    current=b.total[comparable]
    error=a.uncertainty[comparable]+b.uncertainty[comparable]
    change=current-initial
    max_delta=optional_number(controls,'minimum_reportable_difference_rad_um',.008,1e-5,2)
    flags=np.zeros(region.shape,dtype=bool)
    flags[comparable]=(np.abs(change)-error)>=max_delta
    delta=quantiles(change)
    return {'initial_actual_original_sha256':reference.acquisition.fingerprint,'separate_return_original_sha256':returning.acquisition.fingerprint,
            'original_comparison_box_xyxy':base,'known_initial_gradient':quantiles(initial),'known_return_gradient':quantiles(current),
            'same_native_stencil_qualified':int(np.count_nonzero(comparable)),
            'observed_distortion_difference_rad_per_um':delta,'accepted_physical_threshold_rad_um':max_delta,
            'definitely_changed_native_sites':int(np.count_nonzero(flags)),
            'actual_native_high_change_regions':peak_zones(np.where(flags,np.hypot(np.nan_to_num(b.horizontal-a.horizontal),
                                                                                     np.nan_to_num(b.vertical-a.vertical)),0.),
                                                          flags,max_delta,reference.acquisition.pitch)[0]}
