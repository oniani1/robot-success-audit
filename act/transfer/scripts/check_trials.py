"""Independent recount of transfer-study/trials.csv (read-only)."""
import csv, sys, statistics
from collections import defaultdict, Counter
path = sys.argv[1]
rows = list(csv.DictReader(open(path)))
by = defaultdict(dict)
for r in rows:
    by[r['case']][int(r['layout'])] = r
f = lambda r,k: float(r[k])
for case, d in by.items():
    rs = list(d.values())
    print(f"{case:15s} n={len(rs)} peak4={sum(f(r,'peak')==4 for r in rs)} final4={sum(f(r,'final')==4 for r in rs)} "
          f"transfer={sum(int(r['transfer']) for r in rs)} pickup={sum(int(r['pickup']) for r in rs)} anyfree={sum(int(r['n4_released'])>0 for r in rs)} "
          f"end_table={sum(int(r['end_table']) for r in rs)} zmin={min(f(r,'z_m') for r in rs):.4f} zmax={max(f(r,'z_m') for r in rs):.4f}")
o, fr = by['original_fit'], by['frozen_fit']
diff = [int(o[i]['first4']) - int(fr[i]['first4']) for i in range(160)]
print('first4 orig range', min(int(o[i]['first4']) for i in o), max(int(o[i]['first4']) for i in o))
print('first4 frozen range', min(int(fr[i]['first4']) for i in fr), max(int(fr[i]['first4']) for i in fr))
print('diff (orig-frozen) min/median/max', min(diff), statistics.median(diff), max(diff), 'all>0', all(x>0 for x in diff))
print('median seconds', statistics.median(diff)*0.02)
print('diff counter', sorted(Counter(diff).items()))
pr = by['pull_receiver']
print('pull: end_r1&r2', sum(int(r['end_r1']) and int(r['end_r2']) for r in pr.values()),
      'end_l1', sum(int(r['end_l1']) for r in pr.values()), 'end_l2', sum(int(r['end_l2']) for r in pr.values()),
      'end_table', sum(int(r['end_table']) for r in pr.values()))
print('pull z range mm', 1000*min(f(r,'z_m') for r in pr.values()), 1000*max(f(r,'z_m') for r in pr.values()))
print('pull right_N mean range', min(f(r,'right_N') for r in pr.values()), max(f(r,'right_N') for r in pr.values()))
print('pull right_min/max over solves', min(f(r,'right_min_N') for r in pr.values()), max(f(r,'right_max_N') for r in pr.values()))
print('pull left_N/min/max abs max', max(abs(f(r,k)) for r in pr.values() for k in ['left_N','left_min_N','left_max_N']))
print('pull other abs max', max(abs(f(r,k)) for r in pr.values() for k in ['other_N','other_min_N','other_max_N']))
print('pull tail_left (contacts w left arm in last 50)', Counter(int(r['tail_left']) for r in pr.values()))
print('orig: left_N range', min(f(r,'left_N') for r in o.values()), max(f(r,'left_N') for r in o.values()), 'right abs max', max(abs(f(r,k)) for r in o.values() for k in ['right_N','right_min_N','right_max_N']))
print('frozen: right_N<0', sum(f(r,'right_N')<0 for r in fr.values()), 'right_N>0', sum(f(r,'right_N')>0 for r in fr.values()), '>half weight', sum(f(r,'right_N')>0.4905/2 for r in fr.values()))
print('frozen n_left_second>0 (L2 ever touched)', sum(int(r['n_left_second'])>0 for r in fr.values()))
print('frozen tail4==50', sum(int(r['tail4'])==50 for r in fr.values()), 'orig tail4==50', sum(int(r['tail4'])==50 for r in o.values()))
print('frozen n4_released total', sum(int(r['n4_released']) for r in fr.values()), 'of n4', sum(int(r['n4']) for r in fr.values()))
print('frozen final!=4', [(i, r['final']) for i,r in fr.items() if f(r,'final')!=4])
od = by['open_donor']
print('open_donor final4', sum(f(r,'final')==4 for r in od.values()), 'end_table', sum(int(r['end_table']) for r in od.values()), 'final4 with end_l2', sum(f(r,'final')==4 and int(r['end_l2']) for r in od.values()))
print('open_donor final4 & not table & z', Counter((int(r['end_l1']),int(r['end_l2']),int(r['end_r1']),int(r['end_r2']),int(r['end_table'])) for r in od.values()))
# saturations
print('saturations orig', Counter(int(r['saturations']) for r in o.values()).most_common(3), 'frozen', Counter(int(r['saturations']) for r in fr.values()).most_common(3))
print('min_mm median', statistics.median(f(r,'min_mm') for r in o.values()), 'min', min(f(r,'min_mm') for r in o.values()))
