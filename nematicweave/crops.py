"""Reframe actual observations while retaining native camera coordinates and masks."""

from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image

from .contracts import (array_of, box, canonical, digest, optional_integer,
                        optional_number, require)
from .native import open_acquisition, write_zip
from .polarimetry import quantiles


def to_png(values):
    with BytesIO() as file:
        Image.fromarray(values).save(file,format='PNG')
        return file.getvalue()


def actual_source_transform(acquisition):
    captured=acquisition.metadata.get('derived_native_grid')
    if captured is None:
        return {'uncropped_acquisition_sha256':acquisition.fingerprint,'original_native_xy_offset':[0,0],
                'native_binning':1,'absolute_measured_pitch_um':acquisition.pitch}
    require(isinstance(captured,dict),'The recorded physical native-grid transform is invalid.')
    require('original_native_xy_offset' in captured and len(captured['original_native_xy_offset'])==2,
            'The detector crop must retain its original physical origin.')
    require(type(captured.get('native_binning')) is int and captured['native_binning']>=1,
            'The bundled camera grid recorded an invalid lossless stride.')
    return captured


def translated_vertices(anchors, coordinates, factor):
    origin_x,origin_y,width,height=coordinates
    result=[]
    for pair in anchors:
        x,y=pair
        if origin_x<=x<origin_x+width and origin_y<=y<origin_y+height:
            result.append([float((x-origin_x)/factor),float((y-origin_y)/factor)])
    return result


def block_shape(values, factor):
    h,w=values.shape
    return values.reshape(h//factor,factor,w//factor,factor).transpose(0,2,1,3)


def block_original_codes(codes, support, factor):
    if factor==1:
        return codes.astype(np.uint16,copy=True), support.astype(bool,copy=True),support.astype(int)
    observed=block_shape(support,factor)
    fully_observed=observed.all(axis=(2,3))
    code_cube=block_shape(codes.astype(float),factor)
    averages=np.rint(np.mean(np.where(observed,code_cube,0.),axis=(2,3)))
    # A partial block is physically unsupported rather than a diluted signal.
    averages=np.where(fully_observed,averages,0.)
    return averages.astype(np.uint16),fully_observed,observed.sum(axis=(2,3))


def calibrated_crop_controls(acquisition, settings):
    rows,cols=acquisition.shape
    bounds=box(settings.get('native_crop_bounds_xyxy'),cols,rows,'Original crop bounds')
    x0,y0,x1,y1=bounds
    factor=optional_integer(settings,'native_pixel_binning_factor',1,1,8)
    height=y1-y0
    width=x1-x0
    require(width//factor>=4 and height//factor>=4,'Choose enough native pixels for an original analysis window.')
    require(width%factor==0 and height%factor==0,'Crop edges must align with complete native bin groups.')
    return bounds,factor,[height//factor,width//factor]


def set_scoped_header(acquisition, bounds, factor, shape):
    source=acquisition.metadata
    header={key:source[key] for key in ('kind','synthetic','physical_material','angle_convention') if key in source}
    x0,y0,x1,y1=bounds
    width,height=x1-x0,y1-y0
    names=actual_source_transform(acquisition)
    dx,dy=names['original_native_xy_offset']
    previous=names['native_binning']
    proposed=[dx+x0*previous,dy+y0*previous]
    header.update({'kind':acquisition.microscope,'label':acquisition.label[:92]+' · detector region',
                   'synthetic':acquisition.synthetic,'physical_material':acquisition.material,
                   'pixel_pitch_um':acquisition.pitch*factor,'native_width_height':shape[::-1],
                   'direct_parent_acquisition_sha256':acquisition.fingerprint,
                   'derived_native_grid':{'uncropped_acquisition_sha256':names['uncropped_acquisition_sha256'],
                    'original_native_xy_offset':proposed,'native_binning':factor*previous,
                    'absolute_measured_pitch_um':acquisition.pitch*factor,'direct_original_box_xyxy':list(bounds),
                    'native_aggregate_mode':'original detector codes' if factor==1 else 'complete observed native pixel groups only'}})
    for key in ('retardance_wavelength_nm','spectral_full_depth_gain','spectral_fraction_error','spectral_calibration_id','visit_observation'):
        if key in source:
            header[key]=source[key]
    if source.get('centers_xy'):
        header['centers_xy']=translated_vertices(source['centers_xy'],(x0,y0,width,height),factor)
    if source.get('ring_radius_px'):
        header['ring_radius_px']=source['ring_radius_px']/factor
    return header


def numeric_arrays(acquisition, crop, factor):
    files={};exposures=[];stats=[]
    x0,y0,x1,y1=crop
    sl=np.s_[y0:y1,x0:x1]
    for index,exposure in enumerate(acquisition.exposures):
        code=acquisition.planes[exposure.file][sl]
        support=acquisition.covers[exposure.support_file][sl]
        stop=acquisition.planes[exposure.dark_file][sl]
        flat=acquisition.planes[exposure.flat_file][sl]
        target,good,count=block_original_codes(code,support,factor)
        black,_,_=block_original_codes(stop,support,factor)
        open_beam,_,_=block_original_codes(flat,support,factor)
        prefix=f'original-{index:02d}'
        name=f'{prefix}.png'
        mask=f'{prefix}-support.png'
        dark=f'{prefix}-dark.png'
        white=f'{prefix}-flat.png'
        files[name]=to_png(target)
        files[mask]=to_png(np.where(good,255,0).astype(np.uint8))
        files[dark]=to_png(black)
        files[white]=to_png(open_beam)
        if factor>1:
            files[f'{prefix}-support-count.png']=to_png(count.astype(np.uint16))
        meta={'id':exposure.id,'angle_degrees':exposure.angle,'file':name,'support_file':mask,'dark_file':dark,
              'flat_file':white,'exposure_factor':exposure.exposure_factor}
        if exposure.retinal_wavelength_nm is not None:
            meta['wavelength_nm']=exposure.retinal_wavelength_nm
        if exposure.timestamp_ms is not None:
            meta['timestamp_ms']=exposure.timestamp_ms
        exposures.append(meta)
        stats.append({'actual_exposure_id':exposure.id,'actual_new_mask_count':int(good.sum()),
                      'cropped_native_sensor_samples':int(support.sum()),'partially_supported_bin_count':int(((count>0)&~good).sum()),
                      'independently_recorded_native_support_min_max':quantiles(count.ravel()),
                      'original_camera_exposure_sha256':acquisition.file_hashes[exposure.file],
                      'original_support_sha256':acquisition.file_hashes[exposure.support_file]})
    return files,exposures,stats


def make_native_region(acquisition, controls):
    require(acquisition.microscope!='stage','A stage marker archive requires both original comparison frames.')
    bounds,factor,shape=calibrated_crop_controls(acquisition,controls)
    header=set_scoped_header(acquisition,bounds,factor,shape)
    files,exposures,evidence=numeric_arrays(acquisition,bounds,factor)
    header['exposures']=exposures
    if 'teaching-notice.png' in acquisition.files:
        files['teaching-notice.png']=acquisition.files['teaching-notice.png']
    header['member_sha256']={key:digest(item) for key,item in files.items()}
    files['native.json']=canonical(header)
    created=write_zip(files)
    reopened=open_acquisition(created)
    assert reopened.pitch==acquisition.pitch*factor
    result={'current_native_source_sha256':acquisition.fingerprint,'new_region_original_sha256':reopened.fingerprint,
            'new_local_capture_key':reopened.key,'detector_region_from_actual_xyxy':list(bounds),
            'retained_region_camera_shape':list(shape),'actual_physical_grid_transform':header['derived_native_grid'],
            'independent_exposure_evidence':evidence,'is_native_pixel_identity_crop':factor==1}
    return created,result


def match_physical_grids(reference, current, controls):
    base=actual_source_transform(reference)
    scene=actual_source_transform(current)
    root=base['uncropped_acquisition_sha256']
    require(scene['uncropped_acquisition_sha256']==root,'The supplied crops do not descend from the same exact original capture.')
    size=reference.shape
    target=current.shape
    multiplier_a=base['native_binning']
    multiplier_b=scene['native_binning']
    xa,ya=base['original_native_xy_offset']
    xb,yb=scene['original_native_xy_offset']
    intersection=[max(xa,xb),max(ya,yb),min(xa+size[1]*multiplier_a,xb+target[1]*multiplier_b),
                  min(ya+size[0]*multiplier_a,yb+target[0]*multiplier_b)]
    shared=max(0,intersection[2]-intersection[0])*max(0,intersection[3]-intersection[1])
    back=[]
    for x,y in array_of(controls.get('physical_original_coordinates_xy',[]),'Detector material points',0,512):
        al=np.array([(x-xa)/multiplier_a,(y-ya)/multiplier_a])
        bl=np.array([(x-xb)/multiplier_b,(y-yb)/multiplier_b])
        from_good=np.all(al>=0) and al[0]<size[1] and al[1]<size[0]
        to_good=np.all(bl>=0) and bl[0]<target[1] and bl[1]<target[0]
        back.append({'original_uncropped_coordinate_xy':[x,y],'first_subset_local_xy':al.tolist(),
                     'other_subset_local_xy':bl.tolist(),'footprint_in_first_subset':bool(from_good),'footprint_in_other_subset':bool(to_good)})
    return {'uncropped_native_archive_sha256':root,'actual_first_crop_sha256':reference.fingerprint,
            'actual_other_crop_sha256':current.fingerprint,'shared_original_native_footprint_xyxy':intersection if shared else None,
            'uncropped_native_overlap_pixels_count':shared,'transported_detector_material_positions':back,
            'detector_subsets_first':base,'detector_subsets_other':scene}
