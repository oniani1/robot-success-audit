import csv
from collections import Counter
from itertools import combinations
from statistics import mean, median


def load(path):
    with open(path) as f:
        return [{k: (v if k=="source" or v=="" else float(v)) for k,v in row.items()}
                for row in csv.DictReader(f)]


def key(r):
    return tuple(int(r[k]) for k in ("fit","seed","task"))


def comparison(pairs):
    print("pairs",len(pairs))
    for k in ("total","discount","prefix","return175"):
        delta = [s[k]-c[k] for s,c in pairs]
        print(k,"script wins, mean delta",sum(d>0 for d in delta),round(mean(delta),3))


rows = load("episodes.csv")
arms = {a:{key(r):r for r in rows if r["source"]==a} for a in ("center","script")}
for arm, group in arms.items():
    print(arm)
    metrics = "success through clean free rim first_held last_held end tens held_tens down obs_down".split()
    print("fit",*metrics,"mean return")
    for i in [*range(5),"all"]:
        rs = [r for r in group.values() if i=="all" or r["fit"]==i]
        print(i,*(int(sum(r[k] for r in rs)) for k in metrics), round(mean(r["total"] for r in rs),3))
    for horizon in (175,200,300,500):
        print(horizon, {k:sum(0<r[k]<=horizon for r in rs) for k in ("first","cross10","exit10","through_step")})
    print("any flag vs through",Counter((int(r["success"]),int(r["through"])) for r in rs))
    print("free flag vs through",Counter((int(r["free_hit"]),int(r["through"])) for r in rs))
    for k in ("cross10","exit10"):
        print(k,"vs through",Counter((int(r[k]>0),int(r["through"])) for r in rs))
        for r in rs:
            if bool(r[k]) != bool(r["through"]):
                print("discordant",key(r),r[k],r["through"],r["obs_mm"],r["nearest_mm"])
    for k in ("obs_mm","exit_mm","site_exit_mm"):
        print(k,"(FP,FN)",{d:(sum(r[k]<d and not r["through"] for r in rs),
                               sum(r[k]>=d and r["through"] for r in rs)) for d in (4,6,10,34)})
    print("max down",max(r["down"] for r in rs),"different down counts",sum(r["down"]!=r["obs_down"] for r in rs))
    print("through and exit counts",Counter((int(r["passages"]),int(r["exits10"])) for r in rs))
    print("repeated through by fit", Counter(int(r["fit"]) for r in rs if r["passages"]>1))
    print("first vs any clean/free disagreements",sum(r["first_clean"]!=r["clean"] or r["first_free"]!=r["free"] for r in rs))
    print("closest nonpass (mm)",min(r["obs_mm"] for r in rs if not r["through"]))
    print("misses with success by fit",Counter(int(r["fit"]) for r in rs if r["success"] and not r["through"]))
    print("tens all held",sum(r["tens"]==r["held_tens"]>0 for r in rs))

centers = arms["center"]
pairs = [(arms["script"][k],r) for k,r in centers.items()]
print("success script,center",Counter((s["success"],c["success"]) for s,c in pairs))
both = [(s,c) for s,c in pairs if s["success"] and c["success"]]
comparison(both)
print("exceptions",[(key(c),s["total"],c["total"]) for s,c in both if s["total"]<=c["total"]])
print("subset with center through")
split = [(s,c) for s,c in both if c["through"]]
comparison(split)
print("by fit",Counter(int(c["fit"]) for s,c in split),"clean",sum(c["clean"] for s,c in split),
      "minimum return difference",min(s["total"]-c["total"] for s,c in split))
print("subset with both hits and center exit by 175")
comparison([(s,c) for s,c in both if max(s["first"],c["first"])<=175 and 0<c["exit10"]<=175])
passed = [r for r in centers.values() if r["through"]]
print("cross hits",sum(r["cross_hit"] for r in passed))
for label, numbers in (("delay",[r["through_step"]-r["first"] for r in passed]),
                       ("cross reward",[r["cross_reward"] for r in passed]),
                       ("obs radius",[r["obs_mm"] for r in passed]),
                       ("step",[r["through_step"] for r in passed])):
    print(label,min(numbers),median(numbers),max(numbers))
print("exit mm minimum nonpass",min(r["exit_mm"] for r in centers.values() if not r["through"]))
print("through by 200",Counter(r["fit"] for r in passed if r["through_step"]<=200))
print("cross10 by 200",Counter(r["fit"] for r in centers.values() if 0<r["cross10"]<=200))
print("cross time disagreements",sum(r["through_step"]!=r["cross10"] for r in passed))
layouts = [[centers[i,s,t] for i in range(5)] for s in (9017,9018) for t in range(50)]
print("through per layout",Counter(sum(r["through"] for r in rs) for rs in layouts))
different = [(a,b) if a["through"] else (b,a) for rs in layouts for a,b in combinations(rs,2)
             if a["success"] and b["success"] and a["through"] != b["through"]]
print("same layout, center hits, one through: count, no-pass wins, distinct starts",
      len(different),sum(b["total"]>a["total"] for a,b in different),len({key(a)[1:] for a,b in different}))
for i in range(5):
    for passed_flag in (0,1):
        group = [r for r in centers.values() if r["fit"]==i and r["success"] and r["through"]==passed_flag]
        if group:
            print("center hits",i,passed_flag,len(group),round(mean(r["total"] for r in group),2))
clock = load("../learn-review/clock.csv")
print("prior by 200",{k:sum(r[k] for r in clock) for k in ("normal_cross","frozen_cross")})
old = [r for r in load("../learn-review/episodes.csv") if r["source"]=="center"]
assert all(all(r[k]==centers[key(r)][k] for k in ("ball_x","ball_y","goal_x","goal_y")) for r in old)
print("prior through vs no-clock",Counter((r["through"],centers[key(r)]["through"]) for r in old))
