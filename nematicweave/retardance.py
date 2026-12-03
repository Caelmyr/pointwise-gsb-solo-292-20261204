"""Unsigned optical retardance from matched wavelength-specific originals."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .contracts import (array_of, box, number, optional_integer, optional_number,
                        position, require)
from .polarimetry import numerical, quantiles


@dataclass(frozen=True)
class BandWitness:
    field: object
    wavelength_nm: float
    full_modulation_gain: float
    fractional_error: float

    @property
    def image_hash(self):
        return self.field.acquisition.fingerprint

    @property
    def span(self):
        return self.field.acquisition.shape

    def at(self, row, col):
        if not self.field.supported[row,col]:
            return None
        observed=2*self.field.magnitude[row,col]/self.full_modulation_gain
        recorded_residual=2*self.field.residual[row,col]/self.full_modulation_gain
        error=self.fractional_error+recorded_residual
        return float(observed-error),float(observed+error)

    def unnormalized_report(self, row, col):
        current=self.at(row,col)
        return {'native_xy':[col,row], 'native_original_sha256':self.image_hash,
                'recorded_wavelength_nm':self.wavelength_nm, 'same_point_full_modulation_gain':self.full_modulation_gain,
                'measured_retardance_fraction':None if current is None else float(sum(current)/2),
                'measurement_fraction_interval':None if current is None else [float(max(0,current[0])),float(min(1,current[1]))],
                'raw_optical_axis_in_principal_equivalence_degrees':numerical(np.rad2deg(self.field.axial_radians[row,col]))
                if current is not None else None,
                'status':'recorded native polarized texture' if current is not None else 'missing usable native analyzer points'}


def band_wavelength(field, override=None):
    tracked={item.retinal_wavelength_nm for item in field.acquisition.exposures if item.retinal_wavelength_nm is not None}
    if override is None:
        require(len(tracked)==1,'The actual wavelength must be stated on every spectral original.')
        value=next(iter(tracked))
    else:
        value=number(override,'Independent measured wavelength in nanometres',350,1000)
        if tracked:
            require(len(tracked)==1 and abs(next(iter(tracked))-value)<=.002,
                    'The selected wavelength differs from its actual source acquisition.')
    return value


def adopted_bands(fields, controls):
    require(2<=len(fields)<=6,'Two to six spectral observations are supported.')
    first=fields[0]
    require(all(item.acquisition.shape==first.acquisition.shape and np.isclose(item.acquisition.pitch,first.acquisition.pitch)
                for item in fields),'Align spectral originals in material coordinates before a shared retardance fit.')
    require(all(item.acquisition.material==first.acquisition.material for item in fields),
            'The wavelength observations must all belong to the same physical film.')
    require(all(item.harmonic==2 for item in fields),'Choose the original crossed microscopy states.')
    assumed=controls.get('band_gain_fractions')
    errors=controls.get('band_normalized_errors')
    override=controls.get('band_wavelengths_nm')
    if assumed is not None:
        assumed=array_of(assumed,'Independently calibrated full modulation fractions',len(fields),len(fields))
    if errors is not None:
        errors=array_of(errors,'Observed wavelength fractional tolerances',len(fields),len(fields))
    if override is not None:
        override=array_of(override,'Actually measured wavelengths',len(fields),len(fields))
    found=[]
    for q, field in enumerate(fields):
        wavelength=band_wavelength(field,None if override is None else override[q])
        native_gain=field.acquisition.metadata.get('spectral_full_depth_gain')
        sources=field.acquisition.metadata.get('spectral_calibration_id')
        require(native_gain is not None or assumed is not None,
                'A spatially comparable modulation reference is needed for each wavelength.')
        value=number(native_gain if assumed is None else assumed[q],'Spectral full modulation calibration',.001,1.0)
        if native_gain is not None and assumed is not None:
            require(abs(value-native_gain) <= .0005,'A measured spectral calibration was replaced with a different gain.')
        if assumed is None:
            require(isinstance(sources,str) and sources,'The original spectral gain needs a native calibrated reference identity.')
        retained_error=number(field.acquisition.metadata.get('spectral_fraction_error',.003) if errors is None else errors[q],
                              'Recorded spectral dose uncertainty',1e-5,.3)
        found.append(BandWitness(field,wavelength,value,retained_error))
    require(len({item.wavelength_nm for item in found})==len(found),'Choose independent, distinct wavelengths.')
    return found


def merge_intervals(intervals, slack=2e-9):
    kept=[]
    for lower,upper in sorted(intervals):
        if upper<lower:
            continue
        if kept and lower <= kept[-1][1]+slack:
            prior=kept[-1]
            kept[-1]=(prior[0],max(prior[1],upper))
        else:
            kept.append((lower,upper))
    return kept


def intersect_intervals(left, right):
    answer=[]
    i=j=0
    while i<len(left) and j<len(right):
        a,b=left[i]
        c,d=right[j]
        if max(a,c)<=min(b,d):
            answer.append((max(a,c),min(b,d)))
        if b<d:
            i+=1
        else:
            j+=1
    return merge_intervals(answer)


def spectral_branches(fraction, wavelength, span):
    lo,hi=fraction
    cap_lo,cap_hi=span
    if lo>1.0 or hi<0.0:
        return []
    min_period=wavelength*math.asin(math.sqrt(max(0.,lo)))/math.pi
    max_period=wavelength*math.asin(math.sqrt(min(1.,hi)))/math.pi
    minimum=int(math.floor(cap_lo/wavelength))
    maximum=int(math.ceil(cap_hi/wavelength))
    intervals=[]
    for cycle in range(minimum,maximum+1):
        start=cycle*wavelength
        first=(start+min_period,start+max_period)
        second=(start+wavelength-max_period,start+wavelength-min_period)
        for a,b in (first,second):
            if max(a,cap_lo)<=min(b,cap_hi):
                intervals.append((max(a,cap_lo),min(b,cap_hi)))
    return merge_intervals(intervals)


def thickness_window(options):
    low=optional_number(options,'minimum_path_delay_nm',0.,0.,6000.)
    high=optional_number(options,'maximum_path_delay_nm',1450.,low+1e-5,12000.)
    return low,high


def fit_position(bands, point, controls):
    px,py=position(point,bands[0].span[1],bands[0].span[0],'Spectral microscope site')
    x,y=round(px),round(py)
    span=thickness_window(controls)
    accepted=[span]
    records=[]
    for band in bands:
        raw=band.unnormalized_report(y,x)
        values=band.at(y,x)
        if values is None:
            records.append(raw | {'allows_native_retardance_intervals_nm':None})
            continue
        part=spectral_branches(values,band.wavelength_nm,span)
        records.append(raw | {'allows_native_retardance_intervals_nm':[list(pair) for pair in part]})
        accepted=intersect_intervals(accepted,part)
    measured=sum(item['allows_native_retardance_intervals_nm'] is not None for item in records)
    limit=optional_number(controls,'maximum_retardance_span_nm',18.,.001,12000.)
    if measured and not accepted:
        state='inconsistent spectral observations'
    elif len(accepted)==1 and measured>=2 and accepted[0][1]-accepted[0][0]<=limit:
        state='bounded observed retardance'
    elif measured<2:
        state='insufficient independent wavelengths'
    else:
        state='more than one physical retardance remains admissible'
    supported=state=='bounded observed retardance'
    return {
        'physical_status':state, 'original_pixel_xy':[x,y], 'nominal_detector_microns':[x*bands[0].field.acquisition.pitch,y*bands[0].field.acquisition.pitch],
        'original_admissible_sample_range_nm':list(span), 'maximum_accepted_interval_width_nm':limit,
        'independent_supported_wavelengths':measured, 'actual_interval_components_nm':[list(part) for part in accepted],
        'central_certified_delay_nm':sum(accepted[0])/2 if supported else None,
        'branch_width_nm':accepted[0][1]-accepted[0][0] if supported else None,
        'native_wavelength_evidence':records,
    }


def spectral_sites(primary, paired, controls):
    fields=[primary,*paired]
    bands=adopted_bands(fields,controls)
    given=array_of(controls.get('sites_xy',[[primary.acquisition.columns//2,primary.acquisition.rows//2]]),
                   'Spectral original pixel sites',1,160)
    rows=[fit_position(bands,point,controls) for point in given]
    selected=[row for row in rows if row.get('central_certified_delay_nm') is not None]
    return {'actual_material_identity':primary.acquisition.material,'actual_wavelengths_nm':[item.wavelength_nm for item in bands],
            'original_wavelength_sha256':[item.image_hash for item in bands], 'sample_count':len(rows),
            'certified_count':len(selected),'actual_certified_delay_summary_nm':quantiles([row['central_certified_delay_nm'] for row in selected]),
            'retardance_by_original_coordinate':rows}


def spectral_window(primary, paired, controls):
    sides=primary.acquisition.shape
    bounds=box(controls.get('native_bounds', [0,0,sides[1],sides[0]]),sides[1],sides[0], 'Spectral optical region')
    sampling=optional_integer(controls,'probe_step_px',7,1,64)
    x0,y0,x1,y1=bounds
    chosen=[[x,y] for y in range(y0,y1,sampling) for x in range(x0,x1,sampling)]
    require(len(chosen)<=2000,'Use a narrower region or increase the spectral probe spacing.',413)
    witness=adopted_bands([primary,*paired],controls)
    rows=[fit_position(witness,point,controls) for point in chosen]
    good=[item for item in rows if item['central_certified_delay_nm'] is not None]
    without=[item for item in rows if item['physical_status']=='insufficient independent wavelengths']
    phase_conflict=[item for item in rows if item['physical_status']=='inconsistent spectral observations']
    named=[item for item in rows if item not in good and item not in without and item not in phase_conflict]
    return {'spectral_source_sha256':[item.image_hash for item in witness],
            'registered_material_identity':primary.acquisition.material, 'native_region_bounds_xyxy':list(bounds),
            'native_probe_stride':sampling, 'native_sites_count_total':len(rows),'sites_certified_count':len(good),
            'sites_missing_wavelength_count':len(without),'sites_possibly_multiple_branches':len(named),
            'inconsistent_observed_sites':len(phase_conflict),
            'actual_certified_delay_summary_nm':quantiles([item['central_certified_delay_nm'] for item in good]),
            'actual_certified_interval_width_summary_nm':quantiles([item['branch_width_nm'] for item in good]),
            'native_spectral_sites':rows}
