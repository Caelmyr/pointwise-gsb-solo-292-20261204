import sys, json
sys.path.insert(0, '/opt/pointwise-env/site-packages')
sys.path.insert(0, '/workspace')
from pathlib import Path
from nematicweave import n7mission as n7

OUT = Path('/workspace/n7-analysis/out'); OUT.mkdir(exist_ok=True)
indir = Path('/workspace/data/n7-strip-inputs')

print('building strip result ...')
strip, strip_png = n7.build_strip_result(indir, adopted_width=12.0, adopted_lane='left')
(OUT/'n7_strip_result.json').write_text(json.dumps(strip, ensure_ascii=False, indent=1))
(OUT/'n7_strip_preview.png').write_bytes(strip_png)
a = strip['adopted_strip']; rep = strip['ring_comparison']['left']['strip_restricted_replay']
print('ADOPTED legal:', a['legally_shootable'], 'slope', a['slope_abs_dx_dy'],
      'gateU', a['upper_gate_check']['legal'], 'gateL', a['lower_gate_check']['legal'],
      'promised', a['robust_promised_missing_stations'], '/', a['missing_station_total'],
      'tightest', a['tightest_promised_station'])
print('REPLAY decision', rep['decision'], 'charge', rep['signed_charge'],
      'supported', rep['supported_samples'], 'missing', rep['missing_samples'],
      'overlap conflicts', rep['overlap_conflicts'])
arch = strip['ring_comparison']['left']['archival_whole_bag_paired_loop']
print('ARCHIVAL left pair:', arch['decision'], arch['signed_charge'], arch['supported_samples'],
      'conflicts', len(arch['inconsistent_original_points']))
oth = strip['ring_comparison']['right']['archival_whole_bag_paired_loop']
print('ARCHIVAL right pair:', oth['decision'], oth['signed_charge'], oth['supported_samples'])
print('menu rows:', len(strip['strip_menu']))

print('building receiver result ...')
rec, rec_png = n7.build_receiver_result(indir)
(OUT/'n7_receiver_result.json').write_text(json.dumps(rec, ensure_ascii=False, indent=1))
(OUT/'n7_receiver_preview.png').write_bytes(rec_png)
print('prerequisites_pass:', rec['prerequisites']['prerequisites_pass'],
      'arch charge', rec['prerequisites']['archival_signed_contour'], rec['prerequisites']['archival_contour_decision'])
for an in rec['prerequisites']['anchoring']:
    print(' ANCHOR', an['role'], an['status'], 'axis=', an['measured_axis_at_site_deg'],
          'bounds=', an['physically_possible_error_bounds_deg'], '|', an['reason'][:80])
for row in rec['receiver_ledger']:
    print(' LEDGER', row['receiver'], row['decision'], 'Q', row['Q_min'], row['Q_max'],
          'conflicts', row['conflict_cells'], row['evidence_case'][:70])
print('counts', rec['decision_counts'])
print('DONE')
