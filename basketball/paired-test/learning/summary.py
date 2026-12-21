"""Produce fit-level paired results from recordings. No retraining required."""
import csv
from statistics import mean
from model import ROOT, SOURCES

rows=list(csv.DictReader((ROOT/'evaluation.csv').open()))
assert len(rows)==500*len(SOURCES)
bykey={(r['source'],r['fit'],r['seed'],r['task']):r for r in rows}
assert len(bykey)==len(rows)
for r in rows:
    b=bykey['script',r['fit'],r['seed'],r['task']]
    assert all(r[k]==b[k] for k in ('ball_x','ball_y','goal_x','goal_y'))
    assert int(r['through'])<=int(r['success']) and int(r['clean'])<=int(r['through'])
assert len({tuple(r[k] for k in ('ball_x','ball_y','goal_x','goal_y')) for r in rows})==100
with (ROOT/'summary.csv').open('w',newline='') as f:
    out=csv.writer(f)
    metrics=('success','through','clean','end','first_held','last_held')
    out.writerow(['source','fit','N',*metrics,'mean_return'])
    for label in SOURCES:
        for fit in ['0','1','2','3','4','all']:
            g=[r for r in rows if r['source']==label and (fit=='all' or r['fit']==fit)]
            out.writerow([label,fit,len(g),*[sum(int(r[k]) for r in g) for k in metrics],
                          round(mean(float(r['total']) for r in g),3)])
pairs=[(a,bykey['center',i,s,t]) for (m,i,s,t),a in bykey.items() if m=='script']
for a,b in [('0','0'),('0','1'),('1','0'),('1','1')]:
    both=[(x,y) for x,y in pairs if x['success']==a and y['success']==b]
    print('Official hits (original, centered)',a,b,'N',len(both),'more return original',
          sum(float(x['total'])>float(y['total']) for x,y in both))
print('Through at all five fits',sum(all(bykey['center',str(i),s,t]['through']=='1' for i in range(5))
          for s,t in {(r['seed'],r['task']) for r in rows}))
