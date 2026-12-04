import sys
sys.path.insert(0, '/opt/pointwise-env/site-packages')
import numpy as np
from PIL import Image, ImageDraw

ROOT = '/workspace/n7-analysis/extract'

def load(p):
    return np.array(Image.open(p))

def color_mask(a, color=(255,0,0)):
    out = np.zeros((a.shape[0], a.shape[1], 3), dtype=np.uint8)
    m = a > 0
    out[m] = color
    return out

def sheet(items, out, scale=3):
    # items: list of (title, rgb array)
    imgs = []
    for title, rgb in items:
        im = Image.fromarray(rgb).resize((rgb.shape[1]*scale, rgb.shape[0]*scale), Image.NEAREST)
        d = ImageDraw.Draw(im)
        d.rectangle([0,0,150,14], fill=(0,0,0))
        d.text((2,1), title, fill=(255,255,0))
        imgs.append(im)
    w = max(i.width for i in imgs); h = sum(i.height for i in imgs) + 4*len(imgs)
    canvas = Image.new('RGB', (w, h), (40,40,40))
    y = 0
    for im in imgs:
        canvas.paste(im, (0,y)); y += im.height + 4
    canvas.save(out)
    print('wrote', out, canvas.size)

# Gate sheet
go = load(f'{ROOT}/本次扫描架出入口实罩/gate-open.png')
gm = load(f'{ROOT}/本次扫描架出入口实罩/gate-measured.png')
# overlay: open red, measured green, overlap yellow
ov = np.zeros((136,196,3), np.uint8)
ov[gm>0] = (0,180,0)
ov[go>0] = (255,0,0)
ov[(go>0)&(gm>0)] = (255,255,0)
sheet([('gate-open (red) vs gate-measured (green/yellow)', ov)], '/workspace/n7-analysis/gate_overlay.png', scale=4)

# Native crossed supports
items=[]
base=f'{ROOT}/n7-crossed-native'
sup_union = np.zeros((136,196), bool)
for k in range(4):
    s = load(f'{base}/angle-{k}-support.png')
    sup_union |= s>0
    items.append((f'crossed angle-{k} support', color_mask(s,(0,200,255))))
sheet(items, '/workspace/n7-analysis/crossed_supports.png', scale=3)
print('crossed support union count', sup_union.sum())

# history bags supports
for bag in ('n7-one-window-left-charge','n7-one-window-left-flat','n7-one-window-right-charge'):
    items=[]
    u=None
    for k in range(4):
        s = load(f'{ROOT}/{bag}/angle-{k}-support.png')
        u = s>0 if u is None else u|(s>0)
        items.append((f'{bag[:22]} a{k} sup', color_mask(s,(255,128,0))))
    sheet(items, f'/workspace/n7-analysis/{bag}_supports.png', scale=5)
    print(bag, 'union count', int(u.sum()), 'bbox', end=' ')
    ys,xs=np.where(u)
    print('y',ys.min(),ys.max(),'x',xs.min(),xs.max())

# anchoring accept supports
bag='n7-current-anchoring-accept'
items=[]
for k in range(4):
    s = load(f'{ROOT}/{bag}/angle-{k}-support.png')
    items.append((f'anchor accept a{k} sup', color_mask(s,(128,255,128))))
sheet(items, f'/workspace/n7-analysis/{bag}_supports.png', scale=5)
print('anchor accept support counts', [int((load(f"{ROOT}/{bag}/angle-{k}-support.png")>0).sum()) for k in range(4)])

# S41 receiver images
bag='S41-当次旋偏接收原件'
items=[]
for ch in ('J','R','L'):
    lin = load(f'{ROOT}/{bag}/receiver/{ch}-linear.png')
    sup = load(f'{ROOT}/{bag}/receiver/{ch}-support.png')
    g = load(f'{ROOT}/{bag}/receiver/guard.png')
    print(bag, ch, 'linear', lin.dtype, lin.shape, 'minmax', lin.min(), lin.max(), 'uniq', len(np.unique(lin)),
          '| support uniq', np.unique(sup)[:5], 'sup count', int((sup>0).sum()),
          '| guard uniq', np.unique(g)[:5], 'guard count', int((g>0).sum()))
    items.append((f'S41 {ch}-linear', color_mask((lin>0).astype(np.uint8)*255,(0,128,255))))
    items.append((f'S41 {ch}-support', color_mask(sup,(255,0,255))))
g = load(f'{ROOT}/{bag}/receiver/guard.png')
items.append(('S41 guard', color_mask(g,(255,255,0))))
sheet(items, '/workspace/n7-analysis/S41_receiver_masks.png', scale=6)
