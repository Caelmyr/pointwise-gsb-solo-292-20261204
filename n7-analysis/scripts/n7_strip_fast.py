import sys
sys.path.insert(0, '/opt/pointwise-env/site-packages')
sys.path.insert(0, '/workspace')
import numpy as np
from PIL import Image
from nematicweave.native import open_acquisition
from nematicweave.polarimetry import fit_field
from nematicweave.geometry import circle, nearest_coordinates

IN='/workspace/data/n7-strip-inputs'; EX='/workspace/n7-analysis/extract'
go=np.array(Image.open(f'{EX}/本次扫描架出入口实罩/gate-open.png'))>0
YU,YL,DY,DELTA,SMAX,WMIN,WMAX=47,117,70,0.25,0.26,8.0,27.0
acq=open_acquisition(open(f'{IN}/n7-crossed-native.zip','rb').read())
ctrl=dict(saturation_adu=65000,minimum_reference_span_adu=1024,detector_accuracy_adu=2.0,angle_zero_degrees=0.0,
          maximum_analyzer_condition=40.0,maximum_fit_residual=0.012,minimum_modulation=0.012,
          maximum_phase_error_degrees=28.0,exposure_ids=None)
field=fit_field(acq,ctrl)
TGT={}
for name,cen in (('LEFT',[49,82]),('RIGHT',[141,82])):
    p=circle(cen,22,177,acq.shape,acq.pitch)
    ys,xs=nearest_coordinates(p.points,acq.shape)
    xy=np.column_stack([xs,ys]); sup=field.supported[ys,xs]
    mi=np.where(~sup)[0]
    TGT[name]=dict(stations=mi,xy=xy[mi],all_xy=xy,all_sup=sup)

xs_grid=np.arange(196)
def gate_ok_vec(y, centers, w):
    R=w/2+DELTA
    cov=np.abs(xs_grid[None,:]-centers[:,None])<=R+1e-9
    return np.all(go[y][None,:] | ~cov, axis=1)

def cover(mask_xy, cu, cl, w, robust=True):
    t=(mask_xy[:,1]-YU)/DY
    c=cu+(cl-cu)*t
    extra=DELTA if robust else 0.0
    m=w/2-(np.abs(mask_xy[:,0]-c)+extra)
    return int((m>=-1e-9).sum()), float(m.min())

# Coarse-but-fine enumeration: centers step 0.05, widths step 0.25
for lane,ur,lr,tname in (('LEFT',(54,76),(67,90),'LEFT'),('RIGHT',(158,176),(146,168),'RIGHT')):
    T=TGT[tname]['xy']; n=len(T)
    cus=np.arange(ur[0],ur[1]+1e-9,0.05); cls=np.arange(lr[0],lr[1]+1e-9,0.05)
    rows=[]
    for w in np.arange(WMIN,WMAX+1e-9,0.25):
        gu=gate_ok_vec(YU,cus,w); gl=gate_ok_vec(YL,cls,w)
        for cu in cus[gu]:
            for cl in cls[gl]:
                if abs(cl-cu)/DY>SMAX+1e-9: continue
                rc,mm=cover(T,cu,cl,w,True)
                nc,nm=cover(T,cu,cl,w,False)
                rows.append((w,cu,cl,abs(cl-cu)/DY,rc,mm,nc,nm))
    full=[r for r in rows if r[4]==n]
    print(f'\n=== {lane}: total legal-ish strips {len(rows)}, robust-full {len(full)}')
    if full:
        # best worst-margin, then smallest width
        full.sort(key=lambda r:(-r[5], r[0], abs(r[3]-0.2)))
        print(' top robust-full (w,cu,cl,slope,robCov,minMargin,nomCov,nomMin):')
        for r in full[:10]: print('  w=%5.2f cu=%6.2f cl=%6.2f slope=%.3f rob=%d minM=%+.3f nom=%d nomM=%+.3f'%r)
    rows.sort(key=lambda r:(-r[4],-r[5]))
    print(' best coverage rows:')
    for r in rows[:5]: print('  w=%5.2f cu=%6.2f cl=%6.2f slope=%.3f rob=%d minM=%+.3f nom=%d nomM=%+.3f'%r)

# Fixed real run centers exact analysis
runs={'LEFT':{YU:[(56,73)],YL:[(69,88)]},'RIGHT':{YU:[(160,177)],YL:[(148,148),(150,166)]}}
print('\n=== fixed run-center command strips ===')
for lane in ('LEFT','RIGHT'):
    cu=(runs[lane][YU][0][0]+runs[lane][YU][0][1])/2
    # choose lower run: for RIGHT use the long run [150,166]
    lr=[r for r in runs[lane][YL] if r[1]-r[0]>=5][0]
    cl=(lr[0]+lr[1])/2
    T=TGT[lane]['xy']; n=len(T)
    print(f'{lane}: cu={cu} (run {runs[lane][YU][0]}), cl={cl} (run {lr}), slope={abs(cl-cu)/DY:.4f}')
    for w in (8,9,10,11,12,14,16,17,18):
        gu=gate_ok_vec(YU,np.array([cu]),w)[0]; gl=gate_ok_vec(YL,np.array([cl]),w)[0]
        rc,mm=cover(T,cu,cl,w,True); nc,nm=cover(T,cu,cl,w,False)
        print(f'  w={w:2d} gateU={bool(gu)} gateL={bool(gl)} robust={rc}/{n} minM={mm:+.3f} nominal={nc}/{n} nomMin={nm:+.3f}')
    # minimal robust width for these centers
    ws=np.arange(8,27.01,0.01)
    mins=[w for w in ws if cover(T,cu,cl,w,True)[0]==n and gate_ok_vec(YU,np.array([cu]),w)[0] and gate_ok_vec(YL,np.array([cl]),w)[0]]
    print('  smallest grid w with robust full + gates:', mins[0] if mins else None, ' largest:', mins[-1] if mins else None)
