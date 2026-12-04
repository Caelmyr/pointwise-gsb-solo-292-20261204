import sys
sys.path.insert(0, '/opt/pointwise-env/site-packages')
import numpy as np
from PIL import Image

base = '/workspace/n7-analysis/extract/本次扫描架出入口实罩/'
for name in ('gate-open.png','gate-measured.png'):
    a = np.array(Image.open(base+name))
    print('===', name, a.shape, 'uniq', np.unique(a)[:10])
    for y in (47, 117):
        row = a[y]
        nz = np.nonzero(row)[0]
        runs = []
        if len(nz):
            start = prev = nz[0]
            for x in nz[1:]:
                if x == prev+1: prev = x
                else: runs.append((start, prev, int(row[start:prev+1].min()), int(row[start:prev+1].max()))); start=prev=x
            runs.append((start, prev, int(row[start:prev+1].min()), int(row[start:prev+1].max())))
        print(f' y={y}: runs (x0,x1,minval,maxval):', runs)
    # any other rows with nonzero?
    ys = np.nonzero(a.any(axis=1))[0]
    print(' rows with any nonzero:', ys.tolist())
    for y in ys:
        if y not in (47,117):
            print('  extra row', y, np.nonzero(a[y])[0].tolist()[:50])
