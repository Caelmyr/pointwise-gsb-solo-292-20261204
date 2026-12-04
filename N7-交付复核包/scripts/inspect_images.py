import sys
sys.path.insert(0, '/opt/pointwise-env/site-packages')
import numpy as np
from PIL import Image

def show(path):
    im = Image.open(path)
    a = np.array(im)
    print(f"\n== {path}")
    print("mode", im.mode, "size", im.size, "dtype", a.dtype, "shape", a.shape)
    if a.ndim == 3:
        for c in range(a.shape[2]):
            ch = a[...,c]
            print(f" ch{c}: min {ch.min()} max {ch.max()} uniq {len(np.unique(ch))}")
    else:
        u = np.unique(a)
        print("min", a.min(), "max", a.max(), "nuniq", len(u), "uniq sample", u[:20])
        nz = np.argwhere(a != 0)
        if len(nz):
            ys, xs = nz[:,0], nz[:,1]
            print("nonzero bbox y", ys.min(), ys.max(), "x", xs.min(), xs.max(), "count", len(nz))
            if a.shape[0] <= 160 and a.shape[1] <= 220:
                for y in range(a.shape[0]):
                    row = ""
                    for x in range(a.shape[1]):
                        v = int(a[y,x])
                        if v == 0: row += "."
                        elif v <= 255: row += "#" if v>127 else "+"
                        else: row += "@"
                    print(f"{y:3d} {row}")

for p in sys.argv[1:]:
    show(p)
