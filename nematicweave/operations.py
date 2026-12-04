"""Public ordinary measurements and replayable settings for the microscope UI."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .anchoring import anchoring_lattice, anchoring_report, read_witness_pair, signed_axis_comparison
from .analyzer_calibration import analyze_angles, compare_calibrators, calibration_reference_health
from .annuli import stacked_rings, trace_centres, partition_regions
from .contracts import array_of, object_of, require, strict_keys
from .crops import match_physical_grids
from .defects import survey_defects, survey_report, verify_visits
from .director_gradient import compare_derivatives, deformation_report, distortion_line
from .domains import boundary_report, region_tiles, regional_order
from .kinetics import compare_kinetic_regions, temporal_region_report
from .lift import lift_result
from .metrology import physical_zoom_model, unequal_geometry_return
from .mixture import orientation_mixture, orientation_repeat
from .n7mission import receiver_measurement as n7_receiver_measurement
from .n7mission import strip_measurement as n7_strip_measurement
from .polarimetry import detector_point, exposure_report, fit_field, map_readout
from .quality import native_quality_report, paired_quality, threshold_sweep
from .receiving import compare_qualified_receipt
from .render import field_preview, stage_preview
from .retardance import spectral_sites, spectral_window
from .stages import mapping_from_report, paired_axis_discrepancy, stage_alignment
from .stability import camera_state_independence, contour_holdouts, optical_holdouts
from .store import checked_identifier
from .topology import read_loop, read_section, repeated_path_validation


COMMON_ANALYSIS = {
    'saturation_adu':65000,'minimum_reference_span_adu':1024,'detector_accuracy_adu':2,
    'angle_zero_degrees':0,'maximum_analyzer_condition':40.0,'maximum_fit_residual':.012,
    'minimum_modulation':.012,'maximum_phase_error_degrees':28,'exposure_ids':None,
}
COMMON_PREVIEW = {
    'preview_layer':'axis','preview_scale':2,'show_director_rods':False,'director_rod_spacing_px':10,'director_rod_size_px':7.4,
}
LOOP = {
    'center_xy':None,'radius_px':None,'sample_count':177,'vertices_xy':None,'sample_spacing_px':.90,
    'sampling_method':'nearest','maximum_optical_edge_turn_degrees':178.0,'require_nematic_quantization':True,
}
STAGE = {
    'marker_search_radius_px':4,'marker_signal_floor_adu':250,'fit_indices':None,'transform':'rigid',
    'marker_uncertainty_px':.04,'independent_marker_limit_um':1.0,
}
REGION = {
    'native_bounds':None,'vertices_xy':None,'weighted_by_modulation':True,'orientation_histogram_bins':18,'region_coherence_floor':.07,
}
DEFECT = {
    'perimeter_half_width_px':4,'native_bounds':None,'survey_step_px':1,'maximum_optical_edge_turn_degrees':178.0,
    'minimum_component_touches':2,
}
CALIBRATION = {'calibration_regions':None,'minimum_reference_coverage':.75,'reference_axis_accept_limit_deg':.5,
               'maximum_calibration_change_deg':.65}
SPECTRAL={'band_gain_fractions':None,'band_normalized_errors':None,'band_wavelengths_nm':None,
          'minimum_path_delay_nm':0.,'maximum_path_delay_nm':1450.,'maximum_retardance_span_nm':18.}
KINETIC={'observed_visit_input':None,'native_bounds':None,'temporal_minimum_coverage':.48,
         'weighted_by_modulation':True,'region_coherence_floor':.07,'minimum_native_stimulus_step':.2,
         'observed_response_fraction':.5}
QUALITY={'native_bounds':None,'maximum_quality_component_records':12}
GRADIENT={'derivative_radius_px':1,'maximum_optical_native_turn_degrees':132.,'native_bounds':None,
          'high_gradient_rad_per_um':.038,'minimum_reportable_difference_rad_um':.008}
SHELL=LOOP|{'native_sector_tally_count':24,'minimum_report_dropout_sites':1,'radii_px':None,
            'show_each_contour_source_rows':False}
MIXTURE=REGION|{'seed_angle_divisions':36,'maximum_refinement_steps':40,'minimum_independent_group_separation_deg':12.,
                'minimum_observed_group_weight':.13,'orientation_population_weight':'area','maximum_orientation_classes':3,
                'minimum_residual_variance_reduction':.22,'maximum_orientation_component_regions':6,'max_population_axis_difference_deg':18.}
WARP=STAGE|{'degree_of_calibrated_warp':2,'minimum_local_area_scale':.4,'maximum_local_area_scale':2.5}


@dataclass(frozen=True)
class Protocol:
    identity: str
    title: str
    summary: str
    kinds: tuple[str, ...]
    companion_role: str | None
    general_controls: dict
    section: str

    def accepts(self, acquisition):
        return acquisition.microscope in self.kinds

    def public(self):
        return {'id': self.identity, 'name': self.title, 'summary': self.summary,
                'required_original_kinds': list(self.kinds), 'independent_role': self.companion_role,
                'defaults':self.general_controls,
                'section':self.section}


OPTICAL=('crossed','biased')
PROTOCOLS={}
for item in (
    Protocol('exposures','Original analyzer overview','Read actual angles, broad dark-to-flat span, closely spaced analyzer states, saturation and original ratios.',OPTICAL,None,{},'Calibration'),
    Protocol('axis-field','Calibrated optic-axis map','Fit the measured angular harmonic on each supported original detector site.',OPTICAL,None,{},'Calibrated field'),
    Protocol('point','Native polarization point','Inspect the exact original coordinate, per-angle native codes, calibration and angular support.',OPTICAL,None,{'site_xy':None},'Calibrated field'),
    Protocol('section','Director transect','Trace an open native path and report visible phase changes without smoothing through unsupported areas.',OPTICAL,None,LOOP,'Calibrated field'),
    Protocol('loop','Supported closed contour','Compute an uncertainty-qualified signed charge from a complete original contour.',OPTICAL,None,LOOP,'Winding'),
    Protocol('paired-loop','Independent contour revisit','Combine two same-grid independently captured crossed-polarizer regions along one named contour and mark source conflicts.',('crossed',),'crossed camera revisit',LOOP|{'visit_overlap_limit_optical_degrees':5.0},'Winding'),
    Protocol('compare-loops','Actual repeat of a closed contour','Compare independently complete original optical visits for the same signed defect.',OPTICAL,'independent optical visit',LOOP,'Winding'),
    Protocol('scan-winding','Survey local singularities','Inspect supported small lattice contours for signed charge and reproduce representative original paths.',OPTICAL,None,DEFECT,'Winding'),
    Protocol('follow-defects','Signed defect succession','Associate same-sign defects from independently qualified, explicitly registered successive originals. Missing observations remain unresolved.',OPTICAL,'series of same-grid optical visits',DEFECT|{'maximum_revisit_step_um':22.0},'Winding'),
    Protocol('anchor','Measure independent easy axis','Inspect a real biased-polarization return for the expected absolute axis, retaining invalid coordinates.',OPTICAL,None,{'site_xy':None,'expected_axis_degrees':5.443099,'angle_tolerance_degrees':8.,'anchor_box_radius_px':0},'Anchoring'),
    Protocol('anchor-lattice','Anchoring site ledger','Read independent absolute axis evidence at several marked material positions.',OPTICAL,None,{'sites':None,'angle_tolerance_degrees':8.},'Anchoring'),
    Protocol('anchor-drift','Compare absolute anchoring visits','Hold the reference original material position and inspect its actual axis change using a new independently recorded return.',OPTICAL,'independent same-kind return',{'site_xy':None,'angle_tolerance_degrees':8.,'anchor_box_radius_px':0},'Anchoring'),
    Protocol('regional-order','Measured regional orientation','Analyze supported regional orientation and native angular evidence without inferring axis across gaps.',OPTICAL,None,REGION,'Domain texture'),
    Protocol('domain-tiles','Orientation domain map','Compare actual region coherence and measured modal direction at comparable native sampling scale.',OPTICAL,None,{'tile_native_side_px':16,'tile_minimum_native_coverage':.8,'native_bounds':None},'Domain texture'),
    Protocol('field-wall','Read both sides of a domain wall','Compare actual orientation along two separately supported sides of a specified physical boundary.',OPTICAL,None,
             {'vertices_xy':None,'closed_boundary':False,'sample_spacing_px':.85,'comparison_side_offset_px':2.4,'wall_minimum_angle_degrees':24},'Domain texture'),
    Protocol('register-stage','Independent native stage pose','Use actual centroid markers to register current and archived original planes, then test a separate held marker.',('stage',),None,STAGE,'Stage'),
    Protocol('aligned-visit','Registered optical repeat','Apply a checked stage pose to a separate optical return and assess actual native angular difference.',OPTICAL,'independent optical return and stage witness',STAGE|{'axis_difference_limit_degrees':8.0},'Stage'),
    Protocol('fit-analyzer','Fit actual analyzer references','Measure a camera zero from fixed known-axis regions and verify the held native markers.',OPTICAL,None,CALIBRATION,'Calibration'),
    Protocol('compare-calibrator','Check a new calibration visit','Compare physical angle-zero corrections from independently certified reference visits.',OPTICAL,'independent known-axis reference',CALIBRATION,'Calibration'),
    Protocol('calibration-health','Native calibration coverage','Inspect raw native support and calibrated range in each actual reference region.',OPTICAL,None,{},'Calibration'),
    Protocol('signed-lift','Lift physical optic axes','Use independent biased-polarization samples to resolve the crossed direction branch without traversing missing or contradictory evidence.',('crossed',),'independent biased-polarization evidence',{'native_bounds':None,'minimum_direction_link_margin':.12,'maximum_compatible_anchor_disagreement_deg':10,'allowed_anchor_xy':None,'retained_anchor_row_limit':300,'minimum_anchoring_evidence_pixels':1,'sample_points_xy':None},'Anchoring'),
    Protocol('spectral-sites','Bound retardance at original points','Intersect all actually measured spectral intervals on the same native material points.',('crossed',),'one to five separate wavelengths',SPECTRAL|{'sites_xy':None},'Spectral retardance'),
    Protocol('spectral-window','Scan spectral retardance branches','Report the unique, high-uncertainty, and unsupported optical-path possibilities across original positions.',('crossed',),'one to five separate wavelengths',SPECTRAL|{'native_bounds':None,'probe_step_px':7},'Spectral retardance'),
    Protocol('time-switch','Read optical state switching','Use current measured stimulus ticks to read where supported native texture changed and test a time response fit.',OPTICAL,'three to eleven same-grid optical visits',KINETIC,'Switching'),
    Protocol('time-compare','Compare regional switch response','Compare repeated time evidence on different optical regions with the same independent stimulus.',OPTICAL,'three to eleven same-grid optical visits',KINETIC|{'regions_xyxy':None},'Switching'),
    Protocol('annular-difference','Nested contour signatures','Separate measured sign between two original circles from missing arcs.',OPTICAL,None,SHELL,'Winding'),
    Protocol('centre-ledger','Marked defect centre ledger','Track the individually proposed material defects against independently closed original contours.',OPTICAL,None,LOOP|{'native_centres_xy':None,'expected_charges':None,'common_probe_radius_px':12,'minimum_defect_centres_separation_um':0.},'Winding'),
    Protocol('radial-domain','Radial director support','Compare actual radial orientation phase relative to the current native material centre.',OPTICAL,None,{'center_xy':None,'minimum_ring_native_radius_px':3,'maximum_ring_native_radius_px':25,'minimum_radial_selectivity':.6},'Domain texture'),
    Protocol('quality-native','Detector support diagnosis','Measure why actual camera sites were unavailable, from frame masks to angular ambiguity.',OPTICAL,None,QUALITY,'Calibration'),
    Protocol('quality-repeat','Compare native detector coverage','Identify which independently recorded material positions retain or lose observable support.',OPTICAL,'independent same-plane native capture',QUALITY|{'minimum_retained_reference_support':.9},'Calibration'),
    Protocol('threshold-study','Native sensitivity by measured contrast','Test cameras at variable observed modulation thresholds and retain the certified fraction of the original region.',OPTICAL,None,QUALITY|{'axis_signal_floor_sweep':[.006,.012,.020,.04,.075],'maximum_accumulated_camera_uncertainty_deg':12.,'minimum_reported_detectable_area_fraction':.9},'Calibration'),
    Protocol('axis-mixture','Native orientation populations','Identify actual measured populations of material directions rather than a single average.',OPTICAL,None,MIXTURE,'Domain texture'),
    Protocol('mixture-repeat','Independent population return','Compare populated measured optical orientations after another native acquisition.',OPTICAL,'independent same-plane native capture',MIXTURE,'Domain texture'),
    Protocol('deformation-field','Observe director distortions','Read measured splay and bend or their unordered interval from independent neighboring native samples.',OPTICAL,None,GRADIENT,'Domain texture'),
    Protocol('deformation-line','Director deformation transect','Measure local orientation-change components along an original detector line.',OPTICAL,None,GRADIENT|LOOP,'Domain texture'),
    Protocol('deformation-repeat','Director distortion receipt','Check where independent repeat observations prove a difference in native direction gradients.',OPTICAL,'same-plane optical return',GRADIENT,'Domain texture'),
    Protocol('verify-warp','Scale and lens geometry evidence','Calibrate native mapping distortion with held original chart markers.',('stage',),None,WARP,'Stage'),
    Protocol('warped-axis','Distortion-corrected repeat','Transport current native director vectors only where an independent optical distortion chart has support.',OPTICAL,'independent optical return and stage witness',WARP|{'reference_probe_spacing_px':6,'target_points_xy':None,'axis_difference_limit_degrees':6},'Stage'),
    Protocol('held-analyzer','Independent analyzer prediction','Withhold one actual frame and compare its native codes with the remaining phase model.',OPTICAL,None,QUALITY|{'holdout_exposure_ids':None,'holdout_optical_residual_limit':.006},'Calibration'),
    Protocol('held-contour','Optical contour stability','Assess the real sensitivity of a signed charge to withholding independent angular measurements.',OPTICAL,None,LOOP|{'holdout_exposure_ids':None},'Winding'),
    Protocol('original-angle-independence','Independent angular states','Check actual distinct analyzer states and independent raw curvature across the camera.',OPTICAL,None,{'minimum_optical_angle_separation_deg':.6},'Calibration'),
    Protocol('crop-coordinate-match','Compare cropped original coordinate footprints','Keep actual detector source identity when comparing regions of a shared original.',OPTICAL,'second region derived from the same original',{'physical_original_coordinates_xy':None},'Stage'),
    Protocol('fresh-axis-receipt','Compare a fresh same-plane receiver','Report definite and uncertain current axis differences, supported by both actual photographs.',OPTICAL,'independent same-plane native capture',
             {'native_bounds':None,'actual_comparison_axis_limit_deg':8.,'minimum_connected_comparison_area':3,'maximum_comparison_site_groups':12,
              'native_receiver_boxes':None,'individual_tolerance_deg':None},'Domain texture'),
    Protocol('n7-strip','N-7 one-strip placement and replay','Plan the single legal shared strip through the real gate-open masks with the 8-27 cell width, centre-transition slope and +-0.25 drift rules; show which ring stays completable; replay the adopted strip with one historical bag on real original cells and recompute the signed charge, leaving still-unproven angles marked.',('crossed',),None,
             {'adopted_lane':'left','adopted_width':12.0},'N-7 mission'),
    Protocol('n7-receiver','N-7 spin-port receiver ledger','Calibrate the S41-S46 independent J/R/L 16-bit receiver originals from the receipt dark/full rectangles, bound the guard-window signed handedness (R-L)/J over all R+L=J-compatible powers with missing-channel intervals, and adjudicate accept/reject/hold against +0.56 after verifying the signed left ring and the 5.443099 deg absolute easy axis.',('crossed',),None,
             {'receiver_ids':None},'N-7 mission'),
):
    PROTOCOLS[item.identity]=item


def protocol(name):
    item=PROTOCOLS.get(name)
    require(item is not None,'Select a supported normal operation.',404)
    return item


def offered_operations(acquisition):
    return [item.public() for item in PROTOCOLS.values() if item.accepts(acquisition)]


def normalize_controls(item, raw, acquisition):
    controls=object_of(raw,'Measurement settings')
    settings=COMMON_ANALYSIS | COMMON_PREVIEW | item.general_controls
    strict_keys(controls,settings,'Normal measurement settings')
    # A null field means the physical defaults depend on the current original.
    provided={key:value for key,value in controls.items() if value is not None}
    return {key:value for key,value in (settings | provided).items() if value is not None}


def normalized_recipe(raw, acquisition):
    body=object_of(raw,'Normal measurement recipe')
    item=protocol(body.get('operation'))
    require(item.accepts(acquisition),'This original is not the correct detector type for the selected measurement.')
    controls=normalize_controls(item, body.get('settings',{}), acquisition)
    chosen=array_of(body.get('related_capture_ids',[]),'Independent native evidence',0,11)
    related=[checked_identifier(value,'nw') for value in chosen]
    require(len(set(related))==len(related) and acquisition.key not in related,'Use distinct physical original captures.')
    needs={'paired-loop':(1,1),'compare-loops':(1,1),'follow-defects':(1,11),'anchor-drift':(1,1),'aligned-visit':(2,2),
           'compare-calibrator':(1,1),'signed-lift':(1,1),'spectral-sites':(1,5),'spectral-window':(1,5),
           'time-switch':(3,11),'time-compare':(3,11),'quality-repeat':(1,1),'mixture-repeat':(1,1),
           'deformation-repeat':(1,1),'warped-axis':(2,2),'crop-coordinate-match':(1,1),'fresh-axis-receipt':(1,1)}
    minimum,maximum=needs.get(item.identity,(0,0))
    require(minimum<=len(related)<=maximum,
            f'This operation needs independent original resources: {item.companion_role}.' if item.companion_role else 'This operation uses only the selected original.')
    return {'operation':item.identity,'settings':controls,'related_capture_ids':related}


def _with_default_axis_site(field, controls):
    return {'site_xy':[min(field.acquisition.columns-1,69),min(field.acquisition.rows-1,82)]}|controls


def _ordinary(acquisition, recipe, related):
    name=recipe['operation']
    controls=recipe['settings']
    if name=='n7-strip':
        return n7_strip_measurement(acquisition, controls)
    if name=='n7-receiver':
        return n7_receiver_measurement(acquisition, controls)
    if name=='register-stage':
        summary=stage_alignment(acquisition,controls)
        return summary,stage_preview(acquisition,summary,controls)
    if name=='verify-warp':
        summary,_=physical_zoom_model(acquisition,controls)
        displayed={'observed_markers':[{'fit_used':row['fit_used'],'source':row['camera_marker_to'],'current':row['camera_marker_from']}
                                       for row in summary['original_marker_rows']]}
        return summary,stage_preview(acquisition,displayed,controls)
    field=fit_field(acquisition,controls)
    if name=='exposures':
        summary=exposure_report(acquisition,controls)
    elif name=='axis-field':
        summary=map_readout(field)
    elif name=='point':
        summary=detector_point(field,_with_default_axis_site(field,controls)['site_xy'])
    elif name=='section':
        summary=read_section(field,controls)
    elif name=='loop':
        summary=read_loop(field,controls)
    elif name=='paired-loop':
        summary=read_witness_pair(field,fit_field(related[0],controls),controls)
    elif name=='compare-loops':
        summary=repeated_path_validation(field,fit_field(related[0],controls),controls)
    elif name=='scan-winding':
        summary=survey_report(survey_defects(field,controls))
    elif name=='follow-defects':
        summary=verify_visits([field,*[fit_field(item,controls) for item in related]],controls)
    elif name=='anchor':
        summary=anchoring_report(field,_with_default_axis_site(field,controls))
    elif name=='anchor-lattice':
        summary=anchoring_lattice(field,controls)
    elif name=='anchor-drift':
        summary=signed_axis_comparison(field,fit_field(related[0],controls),controls)
    elif name=='regional-order':
        summary=regional_order(field,controls)
    elif name=='domain-tiles':
        summary=region_tiles(field,controls)
    elif name=='field-wall':
        summary=boundary_report(field,controls)
    elif name=='fit-analyzer':
        summary=analyze_angles(field,controls)
    elif name=='compare-calibrator':
        summary=compare_calibrators(field,fit_field(related[0],controls),controls)
    elif name=='calibration-health':
        summary=calibration_reference_health(field,controls)
    elif name=='signed-lift':
        summary=lift_result(field,fit_field(related[0],controls),controls)
    elif name in ('spectral-sites','spectral-window'):
        runner=spectral_sites if name=='spectral-sites' else spectral_window
        summary=runner(field,[fit_field(item,controls) for item in related],controls)
    elif name in ('time-switch','time-compare'):
        runner=temporal_region_report if name=='time-switch' else compare_kinetic_regions
        summary=runner(field,[fit_field(item,controls) for item in related],controls)
    elif name in ('annular-difference','centre-ledger','radial-domain'):
        runner={'annular-difference':stacked_rings,'centre-ledger':trace_centres,'radial-domain':partition_regions}[name]
        summary=runner(field,controls)
    elif name in ('quality-native','threshold-study','axis-mixture','deformation-field','deformation-line','held-analyzer','held-contour','original-angle-independence'):
        runner={'quality-native':native_quality_report,'threshold-study':threshold_sweep,'axis-mixture':orientation_mixture,
                'deformation-field':deformation_report,'deformation-line':distortion_line,'held-analyzer':optical_holdouts,
                'held-contour':contour_holdouts,'original-angle-independence':camera_state_independence}[name]
        summary=runner(field,controls)
    elif name in ('quality-repeat','mixture-repeat','deformation-repeat'):
        runner={'quality-repeat':paired_quality,'mixture-repeat':orientation_repeat,'deformation-repeat':compare_derivatives}[name]
        summary=runner(field,fit_field(related[0],controls),controls)
    elif name=='warped-axis':
        summary=unequal_geometry_return(field,fit_field(related[0],controls),related[1],controls)
    elif name=='crop-coordinate-match':
        summary=match_physical_grids(acquisition,related[0],controls)
    elif name=='fresh-axis-receipt':
        summary=compare_qualified_receipt(field,fit_field(related[0],controls),controls)
    else:
        require(name=='aligned-visit','The named operation has no ordinary handler.')
        stage=stage_alignment(related[1],controls)
        require(stage['independent_decision']=='independently registered','The independent stage witness did not establish a valid shared coordinate frame.')
        summary=paired_axis_discrepancy(field,fit_field(related[0],controls),mapping_from_report(stage),controls)
    return summary,field_preview(field,name,summary,controls)


def result_values(node):
    if isinstance(node, dict):
        return {str(key):result_values(value) for key,value in node.items()}
    if isinstance(node, (list,tuple)):
        return [result_values(value) for value in node]
    if isinstance(node, np.generic):
        return result_values(node.item())
    if isinstance(node, float):
        require(math.isfinite(node), 'An originally unsupported measurement cannot be represented as a calibrated real value.')
    return node


def perform(store, source, candidate):
    acquisition=store.capture(source)
    recipe=normalized_recipe(candidate, acquisition)
    related=[store.capture(key) for key in recipe['related_capture_ids']]
    summary,image=_ordinary(acquisition,recipe,related)
    result={'operation':recipe['operation'],'title':protocol(recipe['operation']).title,
            'synthetic':acquisition.synthetic,'native_source_sha256':acquisition.fingerprint,
            'independent_original_sha256':[item.fingerprint for item in related], 'measurement':result_values(summary)}
    return result,image,recipe
