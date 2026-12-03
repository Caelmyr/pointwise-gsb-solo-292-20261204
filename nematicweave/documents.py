"""Tabular and printable native evidence for inspection handoff."""

from __future__ import annotations

import csv
from io import BytesIO, StringIO
import json
from textwrap import wrap

from PIL import Image, ImageDraw, ImageFont

from .contracts import object_of, require


MAX_REPORT_ROWS = 18_000
MAX_REPORT_COLUMNS = 60
DARK = (30,46,49)
MUTED = (75,102,101)
RULE = (179,204,190)
TEAL = (19,115,99)


def readable_value(value):
    if isinstance(value,bool):
        return 'yes' if value else 'no'
    if value is None:
        return ''
    if isinstance(value,float):
        return format(value,'.8g')
    if isinstance(value,(dict,list)):
        return json.dumps(value,ensure_ascii=False,separators=(',', ':'))
    return str(value)


def scalar_row(value):
    return not isinstance(value,(list,dict))


def read_value_path(data,path):
    current=object_of(data,'Measurement result')
    for piece in path.split('.'):
        if not isinstance(current,dict) or piece not in current:
            return None
        current=current[piece]
    return current


def table_headers(rows):
    ordered={}
    for line in rows:
        for key in line:
            ordered.setdefault(key,None)
            require(len(ordered)<=MAX_REPORT_COLUMNS,'The strict result has too many distinct columns to represent as a CSV.')
    return tuple(ordered)


def spreadsheet_cell(value):
    shown=readable_value(value)
    if isinstance(value,str) and shown.lstrip().startswith(('=','+','-','@','\t','\r')):
        return "'"+shown
    return shown


def rows_csv(items):
    require(len(items)<=MAX_REPORT_ROWS,'Select a narrower set of original observations for CSV export.',413)
    file=StringIO(newline='')
    fieldnames=table_headers(items)
    writer=csv.DictWriter(file,fieldnames=fieldnames)
    writer.writeheader()
    for row in items:
        writer.writerow({key:spreadsheet_cell(value) for key,value in row.items()})
    return file.getvalue().encode('utf-8-sig')


def path_points(report):
    samples=report.get('samples',report.get('section_samples',[]))
    result=[]
    for row in samples:
        display={name:row.get(name) for name in ('sample','drawn_xy','original_xy','supported',
                    'optical_phase_degrees','director_axis_degrees','modulation','phase_error_degrees','sensor_role')}
        if 'distance_um' in row:
            display['physical_distance_um']=row['distance_um']
        result.append(display)
    return result


def path_edges(report):
    return [row.copy() for row in report.get('edges_with_native_touches',[])]


def region_histogram(report):
    return [row.copy() for row in report.get('weighted_axis_distribution',[])]


def regional_cells(report):
    result=[]
    for row in report.get('physical_tile_rows',[]):
        output={key:value for key,value in row.items() if key!='recorded_modulation'}
        if 'recorded_modulation' in row:
            for key, value in row['recorded_modulation'].items():
                output['native_modulation_'+key]=value
        result.append(output)
    return result


def stage_table(report):
    result=[]
    for row in report.get('observed_markers',[]):
        result.append({'marker':row['source']['marker'], 'used_for_fit':row['fit_used'],
                       'source_native_xy':row['source']['actual_original_xy'],
                       'return_native_xy':row['current']['actual_original_xy'],
                       'mapped_actual_xy':row.get('returned_point_in_reference_xy'),
                       'native_mismatch_um':row.get('relative_distance_um'),
                       'within_independent_limit':row['holds_nominal_limit']})
    return result


def exposure_table(report):
    rows=[]
    for current in report.get('exposures',[]):
        native=current['physical_original']
        public={'exposure':native['id'],'recorded_angle_degrees':native['angle_degrees'],
                'normalized_angle_degrees':current['calibrated_angle_degrees'],'native_record':native['file'],
                'original_support':native['support_file'],'captured_valid_pixels':current['source_mask_pixels'],
                'calibrated_pixels':current['calibrated_point_count'],'raw_clipped_pixels':current['saturated_point_count']}
        for field in ('dark_code_range','calibration_span_adu','normalized_adu_fraction','normalized_detector_error'):
            for key,value in current[field].items():
                public[f'{field}_{key}']=value
        rows.append(public)
    return rows


def field_components(report):
    return [{'component':item['component_id'],'evidence_contours':item['contour_area_count'],'charge':item['signed_charge'],
             'original_xy':item['centre_original_xy'],'material_centre_um':item['material_centre_um'],
             'detector_window_xyxy':item['contained_grid_bounds_xyxy'],
             'max_actual_difference_degrees':item['worst_measured_adjacent_phase_turn_degrees'],
             'known_ring_support':item['independently_replayed']['native_support_count']}
            for item in report.get('reported_charge_components',[])]


def anchor_sites(report):
    actual=report.get('physical_results',[report])
    return [{'label':row.get('label','Original anchor'),'native_xy':row['native_anchor_xy'],
             'detector_visit':row['original_source_sha256'],'optical_model':row['phase_harmonic'],
             'expected_degrees':row['expected_angle_degrees'],'tolerance_degrees':row['reference_tolerance_degrees'],
             'raw_sample_count':row['covered_native_pixels'],'requested_count':row['requested_native_pixels'],
             'measured_error_range_degrees':row.get('physically_possible_error_bounds'),'decision':row['status'],
             'reason':row['reason']} for row in actual]


def scalar_table(report):
    flattened=[]
    for key,value in report.items():
        if scalar_row(value):
            flattened.append({'measurement':key,'value':value})
        elif isinstance(value,dict):
            for name, measured in value.items():
                if scalar_row(measured):
                    flattened.append({'measurement':key+'.'+name,'value':measured})
    return flattened


def spectral_table(report):
    rows = report.get('retardance_by_original_coordinate', report.get('native_spectral_sites', []))
    return [{
        'native_image_xy': site['original_pixel_xy'],
        'registered_material_um': site['nominal_detector_microns'],
        'physically_supported_wavelength_count': site['independent_supported_wavelengths'],
        'all_still_admissible_delay_intervals_nm': site['actual_interval_components_nm'],
        'actual_eligible_optical_path_delay_nm': site['central_certified_delay_nm'],
        'native_optical_path_interval_width_nm': site['branch_width_nm'],
        'recorded_status': site['physical_status'],
    } for site in rows]


def kinetic_table(report):
    rows = report.get('actual_native_optical_trajectory', [])
    if not rows and 'same_stimulus_compared_regions' in report:
        for item in report['same_stimulus_compared_regions']:
            region = item['region']
            for step in item['native_time_response']['actual_native_optical_trajectory']:
                rows.append({'native_region': region, **step})
    return rows


def ring_table(report):
    rows = report.get('physical_contour_regions', report.get('qualified_centre_metrics', []))
    return [{key: value for key, value in row.items() if key != 'actual_ring_samples'} for row in rows]


def distortion_table(report):
    if 'actual_distortion_sample_rows' in report:
        return report['actual_distortion_sample_rows']
    return report.get('native_candidate_clusters', report.get('actual_native_high_change_regions', []))


TABLES={
  'path':path_points, 'edges':path_edges, 'orientation-histogram':region_histogram, 'orientation-regions':regional_cells,
  'fiducials':stage_table, 'original-exposures':exposure_table, 'observed-components':field_components, 'anchor-sites':anchor_sites,
  'summary':scalar_table,'spectral-ranges':spectral_table,'kinetic-observations':kinetic_table,
  'closed-native-rings':ring_table,'distortion-native':distortion_table,
}

TABLE_FOR_OPERATION={
 'exposures':'original-exposures','loop':'path','paired-loop':'path','section':'path','scan-winding':'observed-components',
 'regional-order':'orientation-histogram','domain-tiles':'orientation-regions','register-stage':'fiducials',
 'anchor':'anchor-sites','anchor-lattice':'anchor-sites',
 'spectral-sites':'spectral-ranges','spectral-window':'spectral-ranges','time-switch':'kinetic-observations',
 'time-compare':'kinetic-observations','annular-difference':'closed-native-rings','centre-ledger':'closed-native-rings',
 'deformation-field':'distortion-native','deformation-line':'distortion-native','deformation-repeat':'distortion-native',
}


def finding_csv(record, table=None):
    result=object_of(record['result'],'Stored measurement')
    report=object_of(result.get('measurement'),'Original measurement result')
    name=table or TABLE_FOR_OPERATION.get(result['operation'],'summary')
    func=TABLES.get(name)
    require(func is not None,'The selected report table does not exist.',404)
    return name,rows_csv(func(report))


class EvidencePage:
    def __init__(self, pixels=(1110,1460)):
        self.size=pixels
        self.canvas=Image.new('RGB',pixels,(247,250,241))
        self.draw=ImageDraw.Draw(self.canvas)
        self.x=54
        self.y=64
        self.max_y=pixels[1]-68
        self.normal=ImageFont.load_default(size=17)
        self.detail=ImageFont.load_default(size=14)
        self.heading=ImageFont.load_default(size=33)
        self.secondary=ImageFont.load_default(size=21)

    def big_title(self,title):
        self.draw.text((self.x,self.y),title,font=self.heading,fill=DARK)
        self.y+=54

    def section(self,title):
        self.draw.line((self.x,self.y,self.size[0]-self.x,self.y),fill=RULE,width=2)
        self.y+=19
        self.draw.text((self.x,self.y),title,font=self.secondary,fill=TEAL)
        self.y+=34

    def para(self,value, columns=92):
        for paragraph in str(value).splitlines():
            for line in wrap(paragraph,width=columns) or ['']:
                self.draw.text((self.x,self.y),line,font=self.normal,fill=DARK)
                self.y+=25

    def measure_line(self,name,value):
        label=name.replace('_',' ').capitalize()
        if len(label)>41:
            label=label[:39]+'…'
        text=readable_value(value)
        for i,line in enumerate(wrap(text,width=66) or ['—']):
            if i==0:
                self.draw.text((self.x,self.y),label,font=self.detail,fill=MUTED)
            self.draw.text((self.x+345,self.y),line,font=self.normal,fill=DARK)
            self.y+=29

    def photo(self,payload):
        with Image.open(BytesIO(payload)) as raw:
            image=raw.convert('RGB')
        x_limit=self.size[0]-2*self.x
        y_limit=430
        image.thumbnail((x_limit,y_limit),Image.Resampling.NEAREST)
        self.canvas.paste(image,(self.x,self.y))
        self.y+=image.height+23

    def footer(self,index,code):
        y=self.size[1]-44
        self.draw.line((self.x,y-10,self.size[0]-self.x,y-10),fill=RULE,width=1)
        self.draw.text((self.x,y),f'NematicWeave original evidence  |  {code}',font=self.detail,fill=MUTED)
        self.draw.text((self.size[0]-28,y),str(index),font=self.detail,fill=MUTED,anchor='ra')


def printable_result(record, image=None):
    result=record['result']
    raw={**result['measurement']}
    files=[record.get('capture_id'),*record.get('source_ids',[])]
    physical=sorted(set(item for item in files if item))
    reference=record['replay_hash'][:15]
    pages=[]
    sheet=EvidencePage()
    sheet.big_title('NematicWeave | Microscope evidence')
    sheet.para(record['label'])
    sheet.para(result['title'])
    if result['synthetic']:
        sheet.para('Synthetic teaching originals. The report records calculated evidence from these inputs only.')
    sheet.section('Original evidence and physical identity')
    sheet.measure_line('Recorded',record['created_at'])
    sheet.measure_line('Finding',record['id'])
    sheet.measure_line('Result fingerprint',record['replay_hash'])
    sheet.measure_line('Exact primary original',result['native_source_sha256'])
    sheet.measure_line('Independent originals',len(physical)-1)
    if image:
        sheet.section('Observed optical data')
        sheet.photo(image)
    sheet.section('Native result summary')
    summary=scalar_table(raw)
    for value in summary:
        if sheet.y>sheet.max_y-66:
            pages.append(sheet)
            sheet=EvidencePage()
            sheet.big_title('Native result summary')
        sheet.measure_line(value['measurement'],value['value'])
    pages.append(sheet)
    for i,page in enumerate(pages,1):
        page.footer(i,reference)
    output=BytesIO()
    retained=[page.canvas for page in pages]
    retained[0].save(output,format='PDF',resolution=110.0,save_all=True,append_images=retained[1:])
    return output.getvalue()
