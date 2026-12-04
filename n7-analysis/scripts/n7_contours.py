import sys, json
sys.path.insert(0, '/opt/pointwise-env/site-packages')
sys.path.insert(0, '/workspace')
import numpy as np
from nematicweave.native import open_acquisition
from nematicweave.polarimetry import fit_field
from nematicweave.geometry import circle, nearest_coordinates

ZIP = '/workspace/data/n7-strip-inputs/n7-crossed-native.zip'
payload = open(ZIP,'rb').read()
acq = open_acquisition(payload)
print('key', acq.key, 'fp', acq.fingerprint, 'shape', acq.shape, 'microscope', acq.microscope)
ctrl = dict(saturation_adu=65000, minimum_reference_span_adu=1024, detector_accuracy_adu=2.0,
            angle_zero_degrees=0.0, maximum_analyzer_condition=40.0, maximum_fit_residual=0.012,
            minimum_modulation=0.012, maximum_phase_error_degrees=28.0, exposure_ids=None)
field = fit_field(acq, ctrl)
print('supported pixels', int(field.supported.sum()), 'status counts', {i:int((field.status==i).sum()) for i in range(6)})

for name, center in (('LEFT',( [49,82] )), ('RIGHT',( [141,82] ))):
    path = circle(center, 22, 177, acq.shape, acq.pitch)
    ys, xs = nearest_coordinates(path.points, acq.shape)
    xy = np.column_stack([xs,ys])
    sup = field.supported[ys,xs]
    miss = np.where(~sup)[0]
    print(f'\n=== {name} ring center={center} ===')
    print('stations', len(xy), 'supported', int(sup.sum()), 'missing', len(miss))
    # station angle convention: a_i = -pi + i*2pi/177 (app circle)
    ang = np.degrees(-np.pi + np.arange(177)*2*np.pi/177)
    for i in miss:
        print(f'  miss station {i:3d} angle_param {ang[i]:8.3f} deg  nearest_xy=({xy[i,0]},{xy[i,1]})  drawn=({path.points[i,0]:.3f},{path.points[i,1]:.3f}) status={int(field.status[ys[i],xs[i]])}')
    # contiguous segments of missing
    flags = ~sup
    segs=[]
    i=0
    while i<177:
        if flags[i]:
            j=i
            while j+1<177 and flags[j+1]: j+=1
            segs.append((i,j,j-i+1)); i=j+1
        else: i+=1
    print('  linear missing segments (i0,i1,count):', segs)
    # wrapped segments
    if flags[0] and flags[-1]:
        pass
    # xy extent of missing cells
    if len(miss):
        print('  missing xy bbox x', xy[miss,0].min(), xy[miss,0].max(), ' y', xy[miss,1].min(), xy[miss,1].max())
        print('  missing unique cells:', sorted(set(map(tuple, xy[miss].tolist()))))
