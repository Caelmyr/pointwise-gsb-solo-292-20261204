import sys, json, os
sys.path.insert(0, '/opt/pointwise-env/site-packages')
import numpy as np
from PIL import Image
ROOT='/workspace/n7-analysis/extract'
def load(p): return np.array(Image.open(p))
for rid in ('S43','S44','S46'):
    bag=f'{ROOT}/{rid}-当次旋偏接收原件'
    g=load(bag+'/receiver/guard.png')>0
    print(f'\n=== {rid} support maps (24 cols x 16 rows); G=guard, R/L/J support chars ===')
    sr=load(bag+'/receiver/R-support.png')>0
    sl=load(bag+'/receiver/L-support.png')>0
    sj=load(bag+'/receiver/J-support.png')>0
    for y in range(16):
        cells=[]
        for x in range(24):
            if g[y,x]:
                tag=('R' if sr[y,x] else '.')+('L' if sl[y,x] else '.')+('J' if sj[y,x] else '.')
                cells.append(f'{x:2d}:{tag}')
        if cells:
            print(f'y={y:2d} | '+' '.join(cells))
    # classification within guard
    both_missing = g & ~sr & ~sl
    r_only = g & sr & ~sl
    l_only = g & ~sr & sl
    both = g & sr & sl
    print('guard cells: both R&L supported', int(both.sum()), '| R only', int(r_only.sum()), '| L only', int(l_only.sum()), '| neither', int(both_missing.sum()))
    print('J supported in guard', int((g&sj).sum()))
    if both_missing.any():
        ys,xs=np.where(both_missing); print('neither coords:', list(zip(xs.tolist(),ys.tolist())))
