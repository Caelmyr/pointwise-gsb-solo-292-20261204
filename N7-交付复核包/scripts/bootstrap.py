import sys
for p in ('/opt/pointwise-env/site-packages',):
    if p not in sys.path:
        sys.path.insert(0, p)
