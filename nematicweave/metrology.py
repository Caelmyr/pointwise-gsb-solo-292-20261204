"""Calibrate original camera geometry from disturbed independent stage fiducials."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from .contracts import array_of, choice, optional_integer, optional_number, require
from .geometry import weighted_sample
from .polarimetry import numerical, quantiles
from .stages import fiducial_group, selected_fit_markers


@dataclass(frozen=True)
class PlaneWarp:
    source_zero: np.ndarray
    source_scale: float
    target_zero: np.ndarray
    target_scale: float
    coefficients: np.ndarray
    degree: int
    coverage_planes: np.ndarray
    condition: float
    train_rms_px: float
    leave_test_rms_px: float | None

    def design_pts(self, points):
        normalized=(np.asarray(points)-self.source_zero)/self.source_scale
        return terms(normalized,self.degree)

    def target(self, originals):
        return self.design_pts(originals)@self.coefficients*self.target_scale+self.target_zero

    def original_coverage(self, points):
        constraints=self.coverage_planes
        mapped=np.asarray(points)@constraints[:,:2].T+constraints[:,2]
        return np.all(mapped<=1e-8,axis=1)

    def differential(self, image_points):
        originals=np.atleast_2d(np.asarray(image_points,dtype=float))
        local=(originals-self.source_zero)/self.source_scale
        x,y=local.T
        lateral=[np.tile((0.,1.,0.),(len(x),1))]
        along=[np.tile((0.,0.,1.),(len(y),1))]
        if self.degree>=2:
            lateral.append(np.column_stack((2*x,y,np.zeros_like(x))))
            along.append(np.column_stack((np.zeros_like(y),x,2*y)))
        if self.degree==3:
            lateral.append(np.column_stack((3*x*x,2*x*y,y*y,np.zeros_like(x))))
            along.append(np.column_stack((np.zeros_like(y),x*x,2*x*y,3*y*y)))
        from_x=np.concatenate(lateral,axis=1)@self.coefficients
        from_y=np.concatenate(along,axis=1)@self.coefficients
        factor=self.target_scale/self.source_scale
        return np.stack((from_x,from_y),axis=1)*factor

    def invert(self, points, seed, tolerance, iterations):
        goal=np.atleast_2d(np.asarray(points,dtype=float))
        starts=np.atleast_2d(np.asarray(seed,dtype=float)).copy()
        require(starts.shape==goal.shape,'Inverse warp needs a starting location for each original sample.')
        good=np.ones(len(goal),dtype=bool)
        for _ in range(iterations):
            movement=self.target(starts)-goal
            delta=np.linalg.norm(movement,axis=1)
            live=good & (delta>tolerance)
            if not live.any():
                break
            jac=self.differential(starts[live])
            nondegenerate=np.linalg.det(jac)>1e-9
            local=np.flatnonzero(live)
            good[local[~nondegenerate]]=False
            if nondegenerate.any():
                # Our detector convention stores the transform Jacobian as
                # derivatives of each output with respect to input rows.
                step=np.linalg.solve(jac[nondegenerate].transpose(0,2,1),movement[local[nondegenerate]][:,None,:].transpose(0,2,1))[:,:,0]
                excessive=np.linalg.norm(step,axis=1)>60
                good[local[nondegenerate][excessive]]=False
                starts[local[nondegenerate][~excessive]]-=step[~excessive]
        remains=np.linalg.norm(self.target(starts)-goal,axis=1)>tolerance
        eligible=good & ~remains & self.original_coverage(starts)
        return starts,eligible

    def public(self,pitch):
        return {'polynomial_degree':self.degree,'actual_fit_condition':self.condition,
                'measured_fit_rms_um':self.train_rms_px*pitch,
                'left_out_original_error_rms_um':None if self.leave_test_rms_px is None else self.leave_test_rms_px*pitch,
                'source_native_centre':self.source_zero.tolist(),'source_native_scale':self.source_scale,
                'reference_native_centre':self.target_zero.tolist(),'reference_native_scale':self.target_scale,
                'native_warp_coefficients':self.coefficients.tolist(),
                'convex_original_reference_envelope_planes':self.coverage_planes.tolist()}


def terms(points, degree):
    x,y=points.T
    matrix=[np.ones_like(x),x,y]
    if degree>=2:
        matrix.extend((x*x,x*y,y*y))
    if degree==3:
        matrix.extend((x**3,x*x*y,x*y*y,y**3))
    return np.column_stack(matrix)


def normalized_fit(source,target,degree):
    origin_a=source.mean(axis=0)
    scale_a=max(1.,float(np.max(np.linalg.norm(source-origin_a,axis=1))))
    origin_b=target.mean(axis=0)
    scale_b=max(1.,float(np.max(np.linalg.norm(target-origin_b,axis=1))))
    design=terms((source-origin_a)/scale_a,degree)
    cap={1:3,2:6,3:10}[degree]
    require(len(source)>=cap+1,'Provide one more actual marker than the chosen mapping coefficient count.')
    require(np.linalg.matrix_rank(design)==cap,'These native marker positions do not independently constrain the requested transform.')
    condition=float(np.linalg.cond(design))
    require(condition<500,'The original chart leaves a poorly-conditioned spatial distortion fit.')
    unknown=np.linalg.lstsq(design,(target-origin_b)/scale_b,rcond=None)[0]
    return origin_a,scale_a,origin_b,scale_b,design,condition,unknown


def physical_fit(source,target,degree,controls):
    a,sa,b,sb,design,condition,coef=normalized_fit(source,target,degree)
    nominal=design@coef*sb+b
    error=float(np.sqrt(np.mean(np.square(np.linalg.norm(nominal-target,axis=1)))))
    certified_cross_validation=[]
    for skip in range(len(source)):
        include=np.arange(len(source))!=skip
        model=design[include]
        if np.linalg.matrix_rank(model)<design.shape[1]:
            continue
        test=np.linalg.lstsq(model,(target[include]-b)/sb,rcond=None)[0]
        predicted=design[skip]@test*sb+b
        certified_cross_validation.append(float(np.linalg.norm(predicted-target[skip])))
    leave=float(np.sqrt(np.mean(np.square(certified_cross_validation)))) if certified_cross_validation else None
    try:
        hull=ConvexHull(source)
    except QhullError as error:
        raise ValueError('The original marker locations do not enclose a usable detector area.') from error
    transform=PlaneWarp(a,sa,b,sb,coef,degree,hull.equations,condition,error,leave)
    determinant=np.linalg.det(transform.differential(source))
    floor=optional_number(controls,'minimum_local_area_scale',.40,.01,2)
    cap=optional_number(controls,'maximum_local_area_scale',2.5,floor,25)
    require(np.all((determinant>=floor)&(determinant<=cap)),
            'Physical stage fit would fold, compress or reverse the measured native material plane.')
    return transform


def original_marker_pair(acquisition,controls):
    require(acquisition.microscope=='stage','Load an original pair of stage calibration images.')
    first=acquisition.witness['normal-native.png']
    second=acquisition.witness['return-native.png']
    current=fiducial_group(second,acquisition.metadata['return_marker_expected_rounded'],controls,'current')
    reference=fiducial_group(first,acquisition.metadata['source_marker_expected_rounded'],controls,'reference')
    selected=selected_fit_markers(controls,len(reference))
    native_from=[]
    native_to=[]
    for index in sorted(selected):
        row=current[index]
        measured=reference[index]
        require(row.supported and measured.supported,f'The training marker {index+1} lacks actual original support.')
        native_from.append(row.actual_xy)
        native_to.append(measured.actual_xy)
    return current,reference,selected,np.array(native_from),np.array(native_to)


def physical_zoom_model(acquisition,controls):
    current,reference,fit_indices,a,b=original_marker_pair(acquisition,controls)
    model=optional_integer(controls,'degree_of_calibrated_warp',2,1,3)
    recovered=physical_fit(a,b,model,controls)
    retained=[]
    pitch=acquisition.pitch
    tolerance=optional_number(controls,'independent_marker_limit_um',.9,.006,9000)
    for w,(src,expected) in enumerate(zip(current,reference)):
        raw={'marker_index':w,'fit_used':w in fit_indices,'camera_marker_from':src.public(pitch),
             'camera_marker_to':expected.public(pitch)}
        if src.supported and expected.supported:
            predicted=recovered.target([src.actual_xy])[0]
            delta=predicted-expected.actual_xy
            local=recovered.differential([src.actual_xy])[0]
            inside=bool(recovered.original_coverage([src.actual_xy])[0])
            value=float(np.linalg.norm(delta)*pitch)
            raw.update(position_in_reference_xy=predicted.tolist(), current_native_error_um=value,
                       within_interpolation_envelope=inside, measured_local_jacobian_xy=local.tolist(),
                       meets_independent_limit=value<=tolerance and inside)
        else:
            raw.update(meets_independent_limit=None)
        retained.append(raw)
    used=[item for item in retained if not item['fit_used']]
    correct=[item['meets_independent_limit'] for item in used]
    if all(value is True for value in correct):
        outcome='independent geometry supported'
    elif any(value is False for value in correct):
        outcome='independent geometry not proved'
    else:
        outcome='pending independent geometry'
    return {'original_native_stage_sha256':acquisition.fingerprint,'optical_geometry':recovered.public(pitch),
            'original_marker_rows':retained,'independent_physical_error_bound_um':tolerance,
            'held_geometry_decision':outcome,'held_in_fitted_original_plane':sum(item.get('within_interpolation_envelope',False) for item in used),
            'held_actual_position_error_um':quantiles([item['current_native_error_um'] for item in used if 'current_native_error_um' in item])},recovered


def unequal_geometry_return(reference,current,stage,controls):
    require(reference.harmonic==current.harmonic,'Compare matching optical measurement harmonics.')
    require(reference.acquisition.material==current.acquisition.material,'Compare the same material only.')
    require(reference.acquisition.fingerprint!=current.acquisition.fingerprint,'Supply an independent moved original.')
    model,warp=physical_zoom_model(stage,controls)
    require(model['held_geometry_decision']=='independent geometry supported','The stage witness has not passed independent geometric verification.')
    height,width=reference.acquisition.shape
    grid=controls.get('target_points_xy')
    if grid is None:
        step=optional_integer(controls,'reference_probe_spacing_px',6,1,80)
        grid=np.column_stack((np.mgrid[0:height:step,0:width:step][1].ravel(),np.mgrid[0:height:step,0:width:step][0].ravel()))
    else:
        grid=np.asarray(array_of(grid,'Selected original material probe coordinates',1,1200),dtype=float)
    require(grid.ndim==2 and grid.shape[1]==2 and len(grid)<=24000 and np.all(np.isfinite(grid)),
            'The detector correspondence calculation requires supported coordinate pairs.')
    seeds=(grid-warp.target_zero)*warp.source_scale/warp.target_scale+warp.source_zero
    potential,certified=warp.invert(grid,seeds,.008,18)
    source,seen_reference,_,_=weighted_sample(reference.direction,reference.supported,grid)
    observed,seen_visit,_,_=weighted_sample(current.direction,current.supported,potential)
    common=seen_reference&seen_visit&certified
    valid=warp.differential(potential)
    angle=np.angle(observed)/(2*current.harmonic)
    direction=np.column_stack((np.cos(angle),-np.sin(angle)))
    transfer=np.einsum('ni,nij->nj',direction,valid)
    true=np.arctan2(-transfer[:,1],transfer[:,0])
    base=np.angle(source)/(2*reference.harmonic)
    period=np.pi/reference.harmonic
    delta=(true-base+period/2)%period-period/2
    limit=optional_number(controls,'axis_difference_limit_degrees',6,.01,89)
    rows=[]
    for idx,(painted,visit) in enumerate(zip(grid,potential)):
        rows.append({'native_requested_reference_xy':painted.tolist(),'inverting_return_original_xy':visit.tolist(),
                     'observed_both_native_fields':bool(common[idx]),'qualifying_measured_geometry':bool(certified[idx]),
                     'current_original_optical_axis_deg':numerical(np.rad2deg(angle[idx])) if common[idx] else None,
                     'material_frame_axis_degrees':numerical(np.rad2deg(true[idx])) if common[idx] else None,
                     'signed_axis_difference_degrees':numerical(np.rad2deg(delta[idx])) if common[idx] else None,
                     'within_actual_orientation_limit':bool(abs(np.rad2deg(delta[idx]))<=limit) if common[idx] else None})
    differences=np.rad2deg(delta[common])
    return {'reference_original_sha256':reference.acquisition.fingerprint,'current_native_return_sha256':current.acquisition.fingerprint,
            'stage_original_sha256':stage.fingerprint,'physically_verified_transform':model,'requested_probe_count':len(grid),
            'jointly_supported_probe_count':int(common.sum()), 'physical_retained_axis_error':quantiles(differences),
            'known_axis_violations':int(np.count_nonzero(np.abs(differences)>limit)), 'native_orientation_limit_deg':limit,
            'reprojected_native_axis_sites':rows}
