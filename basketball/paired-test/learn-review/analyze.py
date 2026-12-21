"""Control-step metrics from reset and returned observations, checked by episode key."""
import csv
from replay import CACHE, KEYS, np


def index(path):
    out = {}
    with open(path) as file:
        for row in csv.DictReader(file):
            key = row["source"], int(row["fit"]), int(row["seed"]), int(row["task"])
            assert key not in out
            out[key] = row
    return out


def descents(p, height):
    z = p[:,2] - height
    i = np.flatnonzero((z[:-1] > 0) & (z[1:] <= 0))
    f = z[i] / (z[i]-z[i+1])
    xy = p[i,:2] + f[:,None]*(p[i+1,:2]-p[i,:2])
    return i, np.linalg.norm(xy,axis=1)*1000


def score(start, tr):
    p = tr[:,:3].copy()
    p[:,:2] -= start[-3:-1]
    reward, flag = tr[:,3], tr[:,4].astype(bool)
    dist = np.linalg.norm((p-[0,0,.3])*[1,1,2],axis=1)
    assert np.array_equal(flag,dist<=.08) and np.array_equal(reward==10,dist<.08)
    assert np.array_equal(flag,reward==10)
    held = tr[:,7:9].min(1)>0
    first = flag.argmax()
    last = np.flatnonzero(flag)[-1] if first else 0
    idx, radii = descents(p,.249)
    assert len(idx)<=1
    _, site = descents(p,.250)
    nearest = min(radii,default=np.inf)
    cross = int(idx[0])+1 if nearest < 10 else 0
    clear = exit_step = 0
    if cross:
        above = np.flatnonzero(p[:cross,2]>.290)
        below = np.flatnonzero(p[cross:,2]<.208)+cross
        if above.size and below.size:
            a,b = above[-1],below[0]
            if (np.diff(p[cross-1:b+1,2])<0).all():
                exit_step = b
            if (np.diff(p[a:b+1,2])<0).all() and (np.linalg.norm(p[a:b+1,:2],axis=1)<.010).all():
                clear = b
    return dict(ball_x=start[4],ball_y=start[5],goal_x=start[36],goal_y=start[37],
                first=first,success=int(flag.any()),end=int(flag[-1]),first_held=int(held[first]),
                last_held=int(held[-1]),total=sum(float(r) for r in reward),tens=int(flag.sum()),
                final_z=tr[-1,2],down=len(idx),mm=nearest,site_mm=min(site,default=np.inf),
                cross10=cross,exit10=exit_step,clear10=clear,last=last,held_tens=int((flag & held).sum()),
                prefix_return=sum(reward[:first+1]) if first else None,
                discounted=float(reward[1:] @ (.99 ** np.arange(500))),
                free_flag=int((flag & (tr[:,9]==0)).any()),
                no_pads=int((flag & ~held).any()),open_flag=int((flag & (tr[:,5]<0)).any()),
                last_held_step=max(np.flatnonzero(held),default=0),
                cross_reward=reward[cross] if cross else '',cross_flag=int(flag[cross]))


def summarize(rows):
    keys = ("success","first_held","last_held","end","down","through","clean","tens",
            "held_tens","free_flag","no_pads","open_flag")
    for label in ("script","center","minari"):
        group = [r for r in rows if r["source"]==label]
        print(label, {k:sum(r[k] for r in group) for k in keys},
              "mean return",np.mean([r["total"] for r in group]))
        for k in ("mm","site_mm"):
            print(k,{v:sum(r[k]<v for r in group) for v in (4,5,6,10,34,80)})
        for fit in range(5):
            subset = [r for r in group if r["fit"]==fit]
            print(fit, *[sum(r[k] for r in subset) for k in ("success","through","clean","free")],
                  round(np.mean([r["total"] for r in subset]),2))
        print("success by horizon", {t:sum(0<r["first"]<=t for r in group) for t in [100,150,175,200,500]})
        print("both contact at first and end, every max held, ever free flag without through",
              sum(r["first_held"]*r["last_held"] for r in group),
              sum(r["tens"]==r["held_tens"]>0 for r in group),sum(r["free_flag"] and not r["through"] for r in group))
        print("exit10 by horizon", {t:sum(0<r["exit10"]<=t for r in group) for t in [100,150,170,175,180,200,500]})
        print("discounted mean",np.mean([r["discounted"] for r in group]))
        passed = [r for r in group if r["through"]]
        if not passed:
            continue
        values = lambda k: np.array([r[k] for r in passed])
        for k in ("first","last_held_step","last","cross10","clear10","cross_reward","mm","gap_mm","plane_gap_mm"):
            print(k,np.percentile(values(k),[0,50,100]))
        print("cross minus first",np.percentile(values("cross10")-values("first"),[0,25,50,75,100]),
              "last held before first",sum(values("last_held_step")<values("first")),
              "cross flagged",sum(values("cross_flag")))
        print("free passage, nonnegative tick gap, plane gap, missed by free flag",
              sum(values("free")),sum(values("gap_mm")>=0), sum(values("plane_gap_mm")>=0),
              sum(1-values("free_flag")))
    a,b = [[r for r in rows if r["source"]==s] for s in ("script","center")]
    pairs = list(zip(a,b,strict=True))
    assert all(all(x[k]==y[k] for k in ("fit","seed","task")) for x,y in pairs)
    both = [(x,y) for x,y in pairs if x["success"] and y["success"]]
    for k in ("prefix_return","discounted","total"):
        diff = np.array([x[k]-y[k] for x,y in both])
        print(k,"script wins, paired mean difference",int((diff>0).sum()),diff.mean())
    for i in (0,1):
        for j in (0,1):
            sub = [(x,y) for x,y in pairs if x["success"]==i and y["success"]==j]
            print("flags",i,j,"N",len(sub),"script higher return",sum(x["total"]>y["total"] for x,y in sub),
                  "center through",sum(y["through"] for _,y in sub))
    for seed in (9017,9018):
        print(seed,[(sum(x["success"] for x in g if x["seed"]==seed),
                     sum(x["through"] for x in g if x["seed"]==seed)) for g in (a,b)])
    print("center passes per start",np.bincount(np.array([r["through"] for r in b]).reshape(5,-1).sum(0)))
    print("max radius interpolation deviation (mm)",max(abs(r["mm"]-r["tick_mm"]) for r in rows if r["through"]))


if __name__ == "__main__":
    reference = index("../learning/evaluation.csv")
    desc = index("descents.csv")
    rows, starts = [], {}
    for label, fit, seed in KEYS:
        with np.load(CACHE / f"{label}-{fit}-{seed}.npz") as f:
            assert np.array_equal(starts.setdefault(seed, f["starts"]), f["starts"])
            for i,tr in enumerate(f["traces"]):
                key = label,fit,seed,i
                obs = score(starts[seed][i],tr)
                row = dict(source=label,fit=fit,seed=seed,task=i,**obs)
                g = desc.pop(key,{})
                assert bool(g) == bool(row["down"])
                row.update({k:int(g.get(k,0)) for k in ("through","clean","free")})
                row.update({k:float(g[k]) if g.get(k) else "" for k in ("gap_mm","plane_gap_mm")})
                row["tick_mm"] = float(g.get("radius_mm","inf"))
                ref = reference.pop(key)
                for k in ref.keys()-{"source","nearest_mm"}:
                    assert row[k] == float(ref[k]), (key,k,row[k],ref[k])
                assert np.isclose(row["tick_mm"],float(ref["nearest_mm"]),rtol=0,atol=1e-9)
                rows.append(row)
    assert not reference and not desc and len(rows)==1500
    print("Matched",len(rows),"rows. Normal-step disagreements with through",
          {k:sum(bool(r[k]) != bool(r["through"]) for r in rows) for k in ("cross10","exit10","clear10")})
    with open("episodes.csv","w",newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows)
