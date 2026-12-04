import sys, json
sys.path.insert(0, '/opt/pointwise-env/site-packages')
sys.path.insert(0, '/workspace')
import numpy as np
from PIL import Image
from nematicweave.native import open_acquisition
from nematicweave.polarimetry import fit_field
from nematicweave.geometry import circle, nearest_coordinates

IN='/workspace/data/n7-strip-inputs'
EX='/workspace/n7-analysis/extract'
go=np.array(Image.open(f'{EX}/本次扫描架出入口实罩/gate-open.png'))>0
gm=np.array(Image.open(f'{EX}/本次扫描架出入口实罩/gate-measured.png'))>0
YU,YL=47,117; DY=YL-YU; DELTA=0.25; SMAX=0.26; WMIN,WMAX=8.0,27.0

# contour missing stations from master
payload=open(f'{IN}/n7-crossed-native.zip','rb').read()
acq=open_acquisition(payload)
ctrl=dict(saturation_adu=65000, minimum_reference_span_adu=1024, detector_accuracy_adu=2.0,
          angle_zero_degrees=0.0, maximum_analyzer_condition=40.0, maximum_fit_residual=0.012,
          minimum_modulation=0.012, maximum_phase_error_degrees=28.0, exposure_ids=None)
field=fit_field(acq,ctrl)
rings={}
for name,cen in (('LEFT',[49,82]),('RIGHT',[141,82])):
    path=circle(cen,22,177,acq.shape,acq.pitch)
    ys,xs=nearest_coordinates(path.points,acq.shape)
    xy=np.column_stack([xs,ys]); sup=field.supported[ys,xs]
    miss_idx=np.where(~sup)[0]
    rings[name]=dict(xy=xy,miss_idx=miss_idx,miss_xy=xy[miss_idx])

def gate_ok(y,c,w):
    R=w/2+DELTA
    xs=np.arange(acq.shape[1])
    enveloped=np.abs(xs-c)<=R+1e-9
    return bool(np.all(go[y,xs[enveloped]]))

def robust_cover_count(cu,cl,w,target_xy):
    # target (x,y) cells; center line c(y); robust under global +-DELTA x shift
    t=(target_xy[:,1]-YU)/DY
    c=cu+(cl-cu)*t
    margin=w/2-(np.abs(target_xy[:,0]-c)+DELTA)
    return int((margin>= -1e-9).sum()), margin

def nominal_cover_count(cu,cl,w,target_xy):
    t=(target_xy[:,1]-YU)/DY
    c=cu+(cl-cu)*t
    margin=w/2-np.abs(target_xy[:,0]-c)
    return int((margin>= -1e-9).sum()), margin

# gate feasible grids per lane
def gate_candidates(y, xlo, xhi):
    cand=[]
    cs=np.arange(xlo,xhi+1e-9,0.02)
    ws=np.arange(WMIN,WMAX+1e-9,0.05)
    for c in cs:
        for w in ws:
            if gate_ok(y,c,w):
                cand.append((float(c),float(w)))
    return cand

lanes={'LEFT':dict(u_range=(52,78),l_range=(65,92),target=rings['LEFT']['miss_xy']),
       'RIGHT':dict(u_range=(156,181),l_range=(144,170),target=rings['RIGHT']['miss_xy'])}

results={}
for lane,cfg in lanes.items():
    cu_cand=gate_candidates(YU,*cfg['u_range'])
    cl_cand=gate_candidates(YL,*cfg['l_range'])
    print(f'\n===== LANE {lane}: gate-feasible (c,w) pairs top={len(cu_cand)} bottom={len(cl_cand)}')
    T=cfg['target']; nT=len(T)
    best=[]
    for cu,wu in cu_cand:
        for cl,wl in cl_cand:
            w=min(wu,wl)  # same width both rows; gate feasibility must hold for the SAME w
            # note: candidates stored with their own w; require a common w feasible at both gates
        # redo with common w below
    # common-width enumeration: iterate w grid, find feasible centers at each gate
    best_rows=[]
    for w in np.arange(WMIN,WMAX+1e-9,0.1):
        cu_list=[c for c in np.arange(cfg['u_range'][0],cfg['u_range'][1]+1e-9,0.05) if gate_ok(YU,c,w)]
        cl_list=[c for c in np.arange(cfg['l_range'][0],cfg['l_range'][1]+1e-9,0.05) if gate_ok(YL,c,w)]
        for cu in cu_list:
            for cl in cl_list:
                if abs(cl-cu)/DY > SMAX+1e-9: continue
                rc,margin=robust_cover_count(cu,cl,w,T)
                nc,nmar=nominal_cover_count(cu,cl,w,T)
                best_rows.append(dict(w=round(float(w),2),cu=round(float(cu),2),cl=round(float(cl),2),
                                      slope=round(abs(cl-cu)/DY,4),robust=rc,nominal=nc,
                                      min_margin=round(float(margin.min()),3)))
    full=[r for r in best_rows if r['robust']==nT]
    print(f' total feasible strips {len(best_rows)}; robust-full-cover(22 stations) strips {len(full)}')
    if full:
        # rank by min margin desc, then width asc, then slope margin
        full.sort(key=lambda r:(-r['min_margin'], r['w'], abs(r['slope'])))
        print(' top robust-full candidates:')
        for r in full[:12]: print('  ',r)
    # best coverage regardless
    best_rows.sort(key=lambda r:(-r['robust'], -r['min_margin']))
    print(' top coverage candidates (any):')
    for r in best_rows[:8]: print('  ',r)
    results[lane]=best_rows

# Also: what is the minimal width for natural run-center strips?
print('\n=== natural center strips detail ===')
natural={'LEFT':(64.5,78.5),'RIGHT':(168.5,None)}
for lane,(cu,cl0) in natural.items():
    cfg=lanes[lane]; T=cfg['target']
    if cl0 is None:
        # lower natural center: span 148..166 with hole -> use mean of open cells weighted? try 157
        for cl in (157.0,157.5,158.0):
            print(f'RIGHT cu=168.5 cl={cl} slope={abs(cl-168.5)/DY:.4f}')
            for w in (8,10,12,14,16,18,20,22,24,26,27):
                gu=gate_ok(YU,168.5,w); gl=gate_ok(YL,cl,w)
                rc,m=robust_cover_count(168.5,cl,w,T); nc,nm=nominal_cover_count(168.5,cl,w,T)
                print(f'   w={w:5.1f} gateU={gu} gateL={gl} robustCov={rc}/22 minMargin={m.min():+.3f} nominalCov={nc} nomMinMargin={nm.min():+.3f}')
    else:
        print(f'LEFT cu={cu} cl={cl0} slope={abs(cl0-cu)/DY:.4f}')
        for w in (8,10,12,14,16,18,20,22,24,26,27):
            gu=gate_ok(YU,cu,w); gl=gate_ok(YL,cl0,w)
            rc,m=robust_cover_count(cu,cl0,w,T); nc,nm=nominal_cover_count(cu,cl0,w,T)
            print(f'   w={w:5.1f} gateU={gu} gateL={gl} robustCov={rc}/22 minMargin={m.min():+.3f} nominalCov={nc} nomMinMargin={nm.min():+.3f}')
