import sys, json, glob, os
sys.path.insert(0, '/opt/pointwise-env/site-packages')
import numpy as np
from PIL import Image

ROOT='/workspace/n7-analysis/extract'
BAGS=sorted(glob.glob(ROOT+'/S4*'))
ERR=0.004
LINE=0.56

def load(p): return np.array(Image.open(p))

def cell_q_bounds(ri, r0,r1, l0,l1, j0,j1):
    # polygon vertices in (r,l); q=(r-l)/(r+l)
    pts=[]
    def add(r,l):
        if r is None or l is None: return
        if not (r0-1e-12<=r<=r1+1e-12 and l0-1e-12<=l<=l1+1e-12): return
        s=r+l
        if not (j0-1e-12<=s<=j1+1e-12): return
        pts.append((max(r,r0),max(l,l0)))
    for r in (r0,r1):
        for l in (l0,l1): add(r,l)
    for r in (r0,r1):
        for j in (j0,j1): add(r,j-r)
    for l in (l0,l1):
        for j in (j0,j1): add(j-l,l)
    if not pts: return None
    qs=[(r-l)/(r+l) for r,l in pts if r+l>1e-12]
    if not qs: return None
    return min(qs), max(qs), pts

for bag in BAGS:
    rid=os.path.basename(bag).split('-')[0]
    rec=json.load(open(bag+'/receipt.json'))
    dr=[int(v) for v in rec['calibration_rectangles_xyxy_inclusive']['dark']]
    fr=[int(v) for v in rec['calibration_rectangles_xyxy_inclusive']['full']]
    guard=load(bag+'/receiver/guard.png')>0
    gy,gx=np.where(guard)
    print(f'\n########## {rid}  guard cells={guard.sum()} bbox x {gx.min()}..{gx.max()} y {gy.min()}..{gy.max()}')
    chans={}
    for ch in ('J','R','L'):
        raw=load(f'{bag}/receiver/{ch}-linear.png').astype(float)
        sup=load(f'{bag}/receiver/{ch}-support.png')>0
        d=raw[dr[1]:dr[3]+1, dr[0]:dr[2]+1].mean()
        f=raw[fr[1]:fr[3]+1, fr[0]:fr[2]+1].mean()
        p=(raw-d)/(f-d)
        chans[ch]=dict(raw=raw,sup=sup,p=p,d=d,f=f,scale=f-d)
        print(f' {ch}: darkmean={d:.1f} fullmean={f:.1f} span={f-d:.1f} sup_total={int(sup.sum())} guard_sup={int((sup&guard).sum())}/{int(guard.sum())} '
              f'p_guard min/max={p[guard].min():.4f}/{p[guard].max():.4f} raw guard min/max={raw[guard].min():.0f}/{raw[guard].max():.0f} '
              f'patch_sup_dark={int(sup[dr[1]:dr[3]+1,dr[0]:dr[2]+1].sum())}/{(dr[2]-dr[0]+1)*(dr[3]-dr[1]+1)} '
              f'patch_sup_full={int(sup[fr[1]:fr[3]+1,fr[0]:fr[2]+1].sum())}')
    N=int(guard.sum())
    qlo=np.zeros(N); qhi=np.zeros(N); conflicts=[]; rows=[]
    idx=0
    for y in range(guard.shape[0]):
        for x in range(guard.shape[1]):
            if not guard[y,x]: continue
            iv={}
            for ch in ('R','L','J'):
                c=chans[ch]; pv=float(c['p'][y,x])
                if c['sup'][y,x]:
                    iv[ch]=(min(1.0,max(0.0,pv-ERR)), min(1.0,max(0.0,pv+ERR)), pv)
                else:
                    iv[ch]=(0.0,1.0,pv)
            j0,j1,jp=iv['J']
            if j0<=0:
                # J lower not positive: cannot use ratio per rule; record
                rows.append((x,y,'J-NOPOS',iv)); idx+=1; continue
            res=cell_q_bounds(None, *iv['R'][:2], *iv['L'][:2], j0,j1)
            if res is None:
                conflicts.append((x,y,{ch:(round(iv[ch][2],4), c_sup:=bool(chans[ch]['sup'][y,x])) for ch in ('R','L','J')}))
                qlo[idx]=np.nan; qhi[idx]=np.nan
            else:
                lo,hi,_=res; qlo[idx]=lo; qhi[idx]=hi
                rows.append((x,y,'ok',iv,(round(lo,3),round(hi,3))))
            idx+=1
    nconf=len(conflicts)
    if nconf:
        print(f' CONTRADICTION cells: {nconf}')
        for c in conflicts[:20]: print('   conflict', c)
    valid=~np.isnan(qlo)
    Qlo=float(np.nansum(qlo))/N; Qhi=float(np.nansum(qhi))/N
    qmid=np.array([(a+b)/2 for a,b in zip(qlo,qhi) if not np.isnan(a)])
    print(f' WINDOW mean bounds over all {N} guard cells: Q_min={Qlo:.4f} Q_max={Qhi:.4f}  (computed cells {int(valid.sum())}, conflicts {nconf})')
    print(f' midpoint mean (nominal-ish)={qmid.mean():.4f}')
    if nconf: dec='REJECT(contradiction)'
    elif Qlo>=LINE: dec='ACCEPT'
    elif Qhi<LINE: dec='REJECT(below line)'
    else: dec='HOLD'
    print(' DECISION:', dec)
    # per-cell nominal ratios using point normalized values and conservation check
    print(' per-guard-cell detail (x,y,Rp,Lp,Jp,supR,supL,supJ,qlo,qhi):')
    for r in rows:
        x,y,tag=r[0],r[1],r[2]
        iv=r[3]
        sr=bool(chans['R']['sup'][y,x]); sl=bool(chans['L']['sup'][y,x]); sj=bool(chans['J']['sup'][y,x])
        qb=r[4] if len(r)>4 else None
        print(f'   ({x:2d},{y:2d}) R={iv["R"][2]:.3f}[{int(sr)}] L={iv["L"][2]:.3f}[{int(sl)}] J={iv["J"][2]:.3f}[{int(sj)}] q={qb}')
