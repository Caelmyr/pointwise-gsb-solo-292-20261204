import sys, json, glob, os, zipfile
sys.path.insert(0,'/opt/pointwise-env/site-packages')
import numpy as np
from PIL import Image
sys.path.insert(0,'/workspace')
from nematicweave import n7mission as n7

indir = __import__('pathlib').Path('/workspace/data/n7-strip-inputs')
res = json.load(open('/workspace/n7-analysis/out/n7_receiver_result.json'))
rng = np.random.default_rng(20261204)
max_dev = 0.0
for led in res['bags']:
    rid = led['receiver_id']
    bag = n7.load_receiver_bag(indir / f'{rid}-当次旋偏接收原件.zip')
    cal = {ch: n7.calibrated_channel(bag['channels'][ch], bag['receipt']) for ch in ('J','R','L')}
    guard = bag['guard']
    # point conservation residual at certified cells
    resid=[]
    for c in led['guard_cells']:
        x,y=c['x'],c['y']
        rp=cal['R']['normalized'][y,x]; lp=cal['L']['normalized'][y,x]; jp=cal['J']['normalized'][y,x]
        if c['R']['supported'] and c['L']['supported'] and c['J']['supported']:
            resid.append(rp+lp-jp)
    resid=np.array(resid)
    if len(resid):
        print(f"{rid}: certified triple cells={len(resid)} R+L-J residual mean={resid.mean():+.5f} max|.|={np.abs(resid).max():.5f}")
    else:
        print(f"{rid}: no all-three-certified guard cells (one port absent)")
    # dense random cross-check of q bounds for every ok cell
    for c in led['guard_cells']:
        if c['status']!='ok': continue
        x,y=c['x'],c['y']
        iv={}
        for ch in ('R','L','J'):
            e=c[ch]
            iv[ch]=(e['interval'][0], e['interval'][1])
        r0,r1=iv['R']; l0,l1=iv['L']; j0,j1=iv['J']
        # sample triples and keep conservation-compatible via solving j=r+l
        qs=[]
        for _ in range(4000):
            r=rng.uniform(r0,r1); l=rng.uniform(l0,l1)
            j=r+l
            if j0-1e-9<=j<=j1+1e-9 and j>1e-9:
                qs.append((r-l)/j)
        if not qs:
            print('  random found no feasible for', rid,(x,y)); continue
        rlo,rhi=c['q_low'],c['q_high']
        dev=max(rlo-np.min(qs), np.max(qs)-rhi)
        max_dev=max(max_dev,dev)
        if dev>0.02:
            print('  BOUND MISMATCH', rid,(x,y),'poly',rlo,rhi,'rand',np.min(qs),np.max(qs),'dev',dev)
print('max polygon-vs-random bound excursion:', max_dev)
# window means recomputed from cell rows
for led in res['bags']:
    N=led['guard_cell_count']
    los=[c['q_low'] for c in led['guard_cells'] if c['status']=='ok']
    his=[c['q_high'] for c in led['guard_cells'] if c['status']=='ok']
    print(led['receiver_id'], 'Qlo(sum/N)=%.6f Qhi(sum/N)=%.6f conflicts=%d'%(
        sum(los)/N, sum(his)/N, len(led['conflict_cells'])), 'decision', led['decision'])
