"""Independent read of transfer-review CSVs against transfer-study/trials.csv (read-only)."""
import csv, sys
from collections import Counter, defaultdict
root = sys.argv[1]
def rows(p): return list(csv.DictReader(open(f'{root}/{p}')))
study = {(r['layout'], r['case']): r for r in rows('transfer-study/trials.csv')}
review = rows('transfer-review/review_trials.csv')
clear = rows('transfer-review/clearance_trials.csv')
shared, mism, fields = 0, [], set()
for r in review:
    if r['group'] != 'study': continue
    k = (r['layout'], r['case'])
    if k not in study: continue
    s = study[k]
    common = (set(s) & set(r)) - {'group'}
    fields |= common
    shared += 1
    for f in common:
        if s[f] != r[f]:
            try:
                if float(s[f]) == float(r[f]): continue
            except ValueError: pass
            mism.append((k, f, s[f], r[f]))
print('shared runs', shared, 'fields compared', len(fields), 'mismatches', len(mism), mism[:5])
print('review groups', Counter((r['group'], r['case']) for r in review))
fresh = defaultdict(dict)
for r in review + clear:
    if r['group'] == 'fresh': fresh[r['case']][int(r['layout'])] = r
for case, d in fresh.items():
    print(f"fresh {case:14s} n={len(d)} peak4={sum(float(r['peak'])==4 for r in d.values())} end4={sum(float(r['final'])==4 for r in d.values())} transfer={sum(int(r['transfer']) for r in d.values())}")
ct = [r for r in fresh['clear_turn'].values() if float(r['final']) == 4]
print('clear_turn end4', len(ct))
print('  tail4 (of last 50 control samples at 4):', sorted(int(r['tail4']) for r in ct))
print('  tail_exactly_L1==50:', sum(int(r['tail_exactly_L1'])==50 for r in ct), ' tail_free==50:', sum(int(r['tail_free'])==50 for r in ct))
print('  only_L1_500Hz range', min(int(float(r['only_L1_samples_500Hz'])) for r in ct), max(int(float(r['only_L1_samples_500Hz'])) for r in ct),
      ' any_non_L1 max', max(float(r['any_non_L1_500Hz']) for r in ct), ' right_samples max', max(float(r['right_samples_500Hz']) for r in ct))
print('  dy_mm range', min(float(r['dy_mm']) for r in ct), max(float(r['dy_mm']) for r in ct), ' dz_mm range', min(float(r['dz_mm']) for r in ct), max(float(r['dz_mm']) for r in ct))
print('  end_geoms', Counter(r['end_geoms'] for r in ct))
to = [r for r in fresh['turn_open'].values() if float(r['final']) == 4]
print('turn_open end4', len(to), 'dy range', min(float(r['dy_mm']) for r in to), max(float(r['dy_mm']) for r in to), 'end_geoms', Counter(r['end_geoms'] for r in to))
cs = [r for r in fresh['clear_still'].values() if float(r['final']) == 4]
print('clear_still end4', len(cs), 'tail4 all 50:', sum(int(r['tail4'])==50 for r in cs))
