"""Re-run transfer-study paired trials for selected layouts with copied study code; compare to the saved CSV.
Only path constants were changed in the copies (see diff in REPORT). Usage: python run_subset.py 0 1 2 ..."""
import csv, sys
from concurrent.futures import ProcessPoolExecutor
import study

SAVED = r'<project>/transfer-study/trials.csv'

def main(ids):
    saved = {(int(r['layout']), r['case']): r for r in csv.DictReader(open(SAVED))}
    exact = total = 0
    worst = []
    with ProcessPoolExecutor(max_workers=2) as pool, open('repro_trials.csv', 'w', newline='') as out:
        w = None
        for rows in pool.map(study.paired, ids):
            for row in rows:
                if w is None:
                    w = csv.DictWriter(out, row.keys()); w.writeheader()
                w.writerow(row)
                ref = saved[row['layout'], row['case']]
                bad = []
                for k, v in row.items():
                    if k == 'case': continue
                    if float(ref[k]) != float(v):
                        bad.append((k, ref[k], v))
                total += 1
                exact += not bad
                if bad: worst.append((row['layout'], row['case'], bad[:4]))
            print('layout', rows[0]['layout'], 'done', flush=True)
    print(f'rows reproduced bit-exactly on every field: {exact}/{total}')
    for x in worst[:20]: print('DIFF', x)

if __name__ == '__main__':
    main([int(a) for a in sys.argv[1:]])
