import json, urllib.request
BASE='http://127.0.0.1:20692'
def get(path):
    with urllib.request.urlopen(BASE+path, timeout=300) as r:
        return json.loads(r.read().decode())
lib=get('/api/library')
print('captures in store:', len(lib['originals']), '| demos:', len(lib['demos']))
lst=get('/api/findings')['findings']
print('findings total:', len(lst))
for row in sorted(lst, key=lambda r:r['created_at']):
    print(' ', row['id'], row['recipe']['operation'], '|', row['label'][:60], '| hash', row['replay_hash'][:12])
print('\n--- replay checks ---')
allok=True
for row in lst:
    rep=get(f"/api/findings/{row['id']}/replay")
    ok=rep['exact_replay']; allok &= ok
    print(f"{'OK ' if ok else 'DIFF'} {row['id']} {row['recipe']['operation']:16s} recorded={rep['recorded_sha256'][:12]} current={rep['current_sha256'][:12]}")
print('\nALL EXACT REPLAY:', allok)
# fetch previews of the two n7 findings
import urllib.request as u
for fid,name in (('finding-799ca9ab2f6390c18b75a1e5ea96ce','server_strip_preview.png'),
                 ('finding-0c291fc2d7dcd7e453584a5951ae8d','server_receiver_preview.png')):
    data=u.urlopen(f'{BASE}/api/findings/{fid}/preview', timeout=60).read()
    open(f'/workspace/n7-analysis/out/{name}','wb').write(data)
    print('preview', name, len(data), 'bytes')
