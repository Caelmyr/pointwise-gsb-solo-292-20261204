"""Render camera-native optical results without filling unsupported pixels."""

from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .contracts import choice, optional_integer, optional_number, require


BACKGROUND = (20,33,38)
INK = (226,243,227)
LOW = (34,43,53)
TEAL = (48,212,181)
AMBER = (247,176,106)
ROSE = (234,125,143)
MINT = (143,245,197)


def bytes_png(image):
    output = BytesIO()
    image.save(output, 'PNG', optimize=True)
    return output.getvalue()


def scalar_value(value, lo, hi):
    result = np.clip((np.where(np.isfinite(value), value, lo) - lo) / max(hi-lo, 1e-11), 0., 1.)
    return np.round(result * 255).astype(np.uint8)


def camera_gray(exposure, dark=None, flat=None):
    image = np.asarray(exposure, dtype=float)
    if dark is not None and flat is not None:
        image = (image-dark) / np.maximum(flat-dark, 1)
        return Image.fromarray(scalar_value(image, 0, 1))
    high = max(float(np.quantile(image, .998)), 1)
    low = min(float(np.quantile(image, .002)), high - 1.)
    return Image.fromarray(scalar_value(image, low, high))


def axis_palette(phase):
    value = np.where(np.isfinite(phase), phase, 0.)
    channels = [np.cos(value - offset) for offset in (0, 2*np.pi/3, 4*np.pi/3)]
    return np.stack([.58 + .35 * band for band in channels], axis=-1)


def palette_progress(values, colors):
    stops = np.linspace(0, 1, len(colors))
    data = np.clip(np.where(np.isfinite(values), values, 0.), 0., 1.)
    return np.stack([np.interp(data, stops, np.asarray(colors)[:,col]) for col in range(3)], axis=2)


def support_texture(shape):
    yy, xx = np.indices(shape)
    parity = ((xx+yy) // 6 % 2)[..., None]
    return np.where(parity, (22,31,38), (29,39,46)).astype(np.uint8)


def native_phase_canvas(field, mode):
    if mode == 'axis':
        phase = np.angle(field.direction)
        body = axis_palette(phase)
        rgb = np.round(255 * body).astype('uint8')
    elif mode == 'modulation':
        colors = [(18,29,42), (37,84,97), (61,154,128), (196,239,176)]
        magnitude = field.magnitude[field.supported]
        fill = float(np.quantile(magnitude, .98)) if magnitude.size else 1.
        rgb = np.round(palette_progress(field.magnitude / max(fill,.01), colors)).astype('uint8')
    elif mode == 'error':
        colors = [(21,31,43),(50,95,117),(236,166,92),(241,78,78)]
        error = np.rad2deg(field.phase_error) / 28.0
        rgb = np.round(palette_progress(error,colors)).astype('uint8')
    else:
        status = np.asarray([(51,166,127),(67,67,82),(104,78,105),(206,128,111),(77,105,120),(178,155,81)])
        rgb = status[field.status].astype('uint8')
        return Image.fromarray(rgb)
    return Image.fromarray(np.where(field.supported[...,None], rgb, support_texture(field.supported.shape)))


def native_image(acquisition, name, settings=None):
    settings = {} if settings is None else settings
    if name in acquisition.covers:
        return Image.fromarray(acquisition.covers[name].astype(np.uint8)*255, mode='L')
    if name in acquisition.witness:
        return camera_gray(acquisition.witness[name])
    require(name in acquisition.planes, 'The selected original detector file is not displayed.', 404)
    target = acquisition.planes[name]
    if settings.get('calibrate_preview') is True:
        lane = next((item for item in acquisition.exposures if item.file == name),None)
        if lane is not None:
            return camera_gray(target, acquisition.planes[lane.dark_file], acquisition.planes[lane.flat_file])
    return camera_gray(target)


def xy_device(raw, scale, offset=(0,0)):
    return tuple(round(value*scale+translation) for value,translation in zip(raw,offset))


def preview_scale(canvas, settings):
    preferred = optional_integer(settings,'preview_scale',2,1,6)
    shape_limit = max(canvas.size)
    return max(1,min(preferred, 1400 // shape_limit))


def decorate_direction(canvas, field, scale, settings):
    if settings.get('show_director_rods', False) is not True:
        return canvas
    spacing = optional_integer(settings,'director_rod_spacing_px',10,4,48)
    lam = optional_number(settings, 'director_rod_size_px',7.4,1,16)
    axis = field.axial_radians
    draw = ImageDraw.Draw(canvas)
    height,width = field.acquisition.shape
    for y in range(spacing//2,height,spacing):
        for x in range(spacing//2,width,spacing):
            if not field.supported[y,x]:
                continue
            angle = axis[y,x]
            dx,dy = np.cos(angle)*lam/2,-np.sin(angle)*lam/2
            first = xy_device((x-dx,y-dy),scale)
            second = xy_device((x+dx,y+dy),scale)
            draw.line([first,second], fill=(18,22,31), width=4)
            draw.line([first,second], fill=(238,244,233), width=1)
            if field.harmonic == 2:
                other = (x-dy,y+dx),(x+dy,y-dx)
                draw.line([xy_device(other[0],scale),xy_device(other[1],scale)],fill=(210,221,214),width=1)
    return canvas


def contour_marks(draw, rows, scale):
    for point in rows:
        x,y = xy_device(point['drawn_xy'],scale)
        good = point['supported']
        role = point.get('sensor_role')
        color = MINT if role == 'independent return' else TEAL if good else AMBER
        if not good:
            draw.line((x-2,y-2,x+2,y+2),fill=color,width=2)
            draw.line((x-2,y+2,x+2,y-2),fill=color,width=2)
        else:
            draw.ellipse((x-1,y-1,x+1,y+1),fill=color)


def sample_point(draw, xy, scale, color=TEAL, radius=8):
    x,y = xy_device(xy,scale)
    draw.ellipse((x-radius,y-radius,x+radius,y+radius),outline=color,width=2)
    draw.line((x-radius-3,y,x+radius+3,y),fill=color,width=1)
    draw.line((x,y-radius-3,x,y+radius+3),fill=color,width=1)


def issue_bounding_boxes(draw, summary, scale):
    for item in summary.get('reported_charge_components', []):
        x0,y0,x1,y1 = item['contained_grid_bounds_xyxy']
        a,b = xy_device((x0,y0),scale), xy_device((x1,y1),scale)
        c = AMBER if item['signed_charge'] > 0 else ROSE
        draw.rectangle((a,b),outline=c,width=2)
        draw.text((a[0]+2,a[1]+2),f'{item["signed_charge"]:+.2f}',fill=c,stroke_width=1,stroke_fill=BACKGROUND)


def draw_measurement(canvas, operation, summary, scale):
    draw = ImageDraw.Draw(canvas)
    if operation in ('loop', 'paired-loop'):
        contour_marks(draw,summary['samples'],scale)
    elif operation == 'section':
        contour_marks(draw,summary['section_samples'],scale)
    elif operation == 'scan-winding':
        issue_bounding_boxes(draw,summary,scale)
    elif operation in ('point', 'anchor'):
        xy = summary['column_row'] if operation == 'point' else summary['native_anchor_xy']
        color = {'reject':ROSE,'pending':AMBER,'accept':TEAL}.get(summary.get('status'),TEAL)
        sample_point(draw,xy,scale,color)
    elif operation == 'regional-order':
        shape=summary['native_region']
        if shape['kind']=='rectangle':
            x0,y0,x1,y1=shape['native_bounds_xyxy']
            draw.rectangle((xy_device((x0,y0),scale),xy_device((x1,y1),scale)),outline=TEAL,width=2)
        else:
            pts=[xy_device(item,scale) for item in shape['original_vertices_xy']]
            draw.line(pts+[pts[0]],fill=TEAL,width=2)
    elif operation == 'field-wall':
        for record in summary['measured_boundary_sections']:
            color = ROSE if record['touches_distinct_domains'] is True else AMBER if record['touches_distinct_domains'] is None else TEAL
            x,y=xy_device(record['boundary_original_xy'],scale)
            draw.ellipse((x-1,y-1,x+1,y+1),fill=color)
    return canvas


def labeled_canvas(canvas, title, subtitle):
    height = canvas.height+62
    panel = Image.new('RGB', (max(canvas.width, 260),height), BACKGROUND)
    panel.paste(canvas, (0,0))
    draw = ImageDraw.Draw(panel)
    draw.text((12,canvas.height+10),title,fill=INK)
    draw.text((12,canvas.height+31),subtitle, fill=(158,183,180))
    draw.line((12,height-12,min(85,panel.width-14),height-12),fill=TEAL,width=2)
    return panel


def field_preview(field, operation, summary, settings):
    mode=choice(settings.get('preview_layer','axis'),('axis','modulation','error','support'),'Detector view layer')
    background=native_phase_canvas(field,mode)
    scale=preview_scale(background,settings)
    width,height=background.size
    canvas=background.resize((width*scale,height*scale),Image.Resampling.NEAREST)
    decorate_direction(canvas,field,scale,settings)
    draw_measurement(canvas,operation,summary,scale)
    period=180//field.harmonic
    class_name='Synthetic microscope original' if field.acquisition.synthetic else 'Native microscope original'
    foot=f'{field.acquisition.columns} x {field.acquisition.rows} original pixels | axis equivalence {period} deg'
    return bytes_png(labeled_canvas(canvas,class_name,foot))


def stage_preview(acquisition, report, settings):
    src=native_image(acquisition,'normal-native.png').convert('RGB')
    returned=native_image(acquisition,'return-native.png').convert('RGB')
    scale=preview_scale(src,settings)
    a=src.resize((src.width*scale,src.height*scale),Image.Resampling.NEAREST)
    b=returned.resize(a.size,Image.Resampling.NEAREST)
    separation=4
    panel=Image.new('RGB',(a.width+b.width+separation,a.height),BACKGROUND)
    panel.paste(a,(0,0))
    panel.paste(b,(a.width+separation,0))
    draw=ImageDraw.Draw(panel)
    for row in report['observed_markers']:
        color=TEAL if row['fit_used'] else AMBER
        if row['source']['actual_original_xy'] is not None:
            sample_point(draw,row['source']['actual_original_xy'],scale,color,6)
        if row['current']['actual_original_xy'] is not None:
            shifted=row['current']['actual_original_xy'][:]
            shifted[0] += (a.width+separation)/scale
            sample_point(draw,shifted,scale,color,6)
    return bytes_png(labeled_canvas(panel,'Synthetic independent stage observations','Reference original at left | current original at right'))
