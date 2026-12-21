"""Run in holdout-check after replay.py. The reference table is only opened after scoring."""
import csv
import math

import numpy as np
from replay import CACHE, JOBS, POLICIES


def exits(ball, goal, plane=.249):
    """Only positions from the reset and returned observations enter this metric."""
    z = ball[:,2]
    candidates = []
    for j in np.flatnonzero((z[:-1] > plane) & (z[1:] <= plane)):
        f = (z[j]-plane)/(z[j]-z[j+1])
        xy = (1-f)*ball[j,:2] + f*ball[j+1,:2]
        mm = 1000*np.linalg.norm(xy-goal)
        low = np.flatnonzero(z[j+1:] < plane-.041)
        exit_step = 0
        if len(low) and z[:j+1].max() > plane+.041:
            last = j+1+low[0]
            if (np.diff(z[j:last+1]) < 0).all():
                exit_step = last
        candidates.append((mm, j+1, exit_step))
    return candidates


def physical(ticks, goal):
    xy = ticks[:,:2]-goal
    z = ticks[:,2]-.249
    events = np.flatnonzero((z[1:] <= 0) & (z[:-1] > 0))
    radius = np.inf
    crossing = clean = free = rim = count = first_clean = first_free = 0
    for j in events:
        p = xy[j] + (xy[j+1]-xy[j])*(z[j]/(z[j]-z[j+1]))
        distance = 1000*math.hypot(*p)
        radius = min(radius, distance)
        a = np.flatnonzero(z[:j+1] > .041)
        b = np.flatnonzero(z[j+1:] < -.041)
        if distance >= 34 or not a.size or not b.size:
            continue
        start, stop = a[-1], j+2+b[0]
        if ticks[j:stop,3].max() >= 2 or np.any(z[j+1:stop] >= z[j:stop-1]):
            continue
        count += 1
        rim |= int((ticks[start:stop,3].astype(int) & 1).any())
        clear = not ticks[start:stop,3].any() and (np.diff(z[start:stop]) < 0).all()
        strict = int(clear and np.linalg.norm(xy[start:stop],axis=1).max() < .004)
        if not crossing:
            crossing, first_clean, first_free = j//5+1, strict, int(clear)
        free |= int(clear)
        clean |= strict
    return dict(down=len(events), nearest_mm=radius, through=int(bool(crossing)), clean=clean,
                through_step=crossing, free=free, rim=rim, passages=count,
                first_clean=first_clean, first_free=first_free)


def score(start, obs, ticks):
    goal = start[36:38]
    ball = obs[:,:3]
    rewards, hits, held = obs[:,3], obs[:,4].astype(bool), obs[:,5].astype(bool)
    d2 = ((ball[:,:2]-goal)**2).sum(1) + 4*(ball[:,2]-.3)**2
    assert np.array_equal(hits, d2 <= .08**2)
    assert np.array_equal(rewards == 10, d2 < .08**2)
    assert np.array_equal(hits,rewards == 10)
    first = hits.argmax()
    events = exits(ball, goal)
    cross = min((t for r,t,_ in events if r < 10), default=0)
    confirmed = min((e for r,_,e in events if r < 10 and e), default=0)
    site = exits(ball, goal, .25)
    result = physical(ticks,goal)
    t = result["through_step"]
    return dict(ball_x=start[4],ball_y=start[5],goal_x=goal[0],goal_y=goal[1],
                first=first,success=int(hits.any()),end=int(hits[-1]),first_held=int(held[first]),
                last_held=int(held[-1]),total=sum(rewards.tolist()),tens=hits.sum(),final_z=ball[-1,2],
                **result,obs_down=len(events),cross10=cross,exit10=confirmed,
                exits10=sum(r<10 and e>0 for r,_,e in events),
                obs_mm=min((r for r,_,_ in events),default=np.inf),
                exit_mm=min((r for r,_,e in events if e),default=np.inf),
                site_exit_mm=min((r for r,_,e in site if e),default=np.inf),
                held_tens=(held & hits).sum(),free_hit=int((hits & (ticks[::5,3]==0)).any()),
                cross_reward=rewards[t] if t else '',cross_hit=int(hits[t]),
                prefix=sum(rewards[:first+1].tolist()) if first else '',
                return175=sum(rewards[1:176].tolist()),
                discount=rewards[1:] @ (.99**np.arange(500)))


def main():
    rows = {}
    starts = {}
    for arm, fit, seed in JOBS:
        with np.load(CACHE/f"{arm}-{fit}-{seed}.npz") as replay:
            batch = replay["starts"]
            assert np.array_equal(batch, starts.setdefault(seed,batch))
            for i,(o,tr,raw) in enumerate(zip(batch,replay["obs"],replay["ticks"],strict=True)):
                rows[arm,fit,seed,i] = dict(source=arm, fit=fit, seed=seed, task=i, **score(o,tr,raw))
    assert len(rows) == 1000
    with open("episodes.csv","w",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=next(iter(rows.values())).keys())
        writer.writeheader()
        writer.writerows(rows.values())
    seen = set()
    errors = []
    worst = 0.
    with (POLICIES/"evaluation.csv").open() as file:
        for ref in csv.DictReader(file):
            key = ref["source"],int(ref["fit"]),int(ref["seed"]),int(ref["task"])
            assert key not in seen
            seen.add(key)
            for k,value in ref.items():
                x = rows[key][k]
                if k=="source" or x == float(value):
                    continue
                delta = abs(x-float(value))
                if k=="nearest_mm":
                    worst = max(worst,delta)
                    if delta <= 1e-9:
                        continue
                errors.append((key,k,x,value))
    assert seen == rows.keys()
    print("Reference rows, mismatches, maximum radius error (mm)",len(seen),len(errors),worst)
    assert not errors, errors[:5]
    layouts = np.vstack(list(starts.values()))[:,[4,5,36,37]]
    for arm in ("script","center"):
        with np.load(POLICIES.parent/f"{arm}-data.npz") as demos:
            train = demos["x"][:,0][:,[4,5,36,37]]
        assert len(np.unique(np.vstack([layouts,train]),axis=0)) == 150
        print(arm,"min layout distance mm",np.linalg.norm(layouts[:,None]-train,axis=2).min()*1000)
    for folder in (POLICIES, POLICIES.parent):
        matched = np.zeros(9, dtype=int)
        for fit in range(5):
            # CPU float32 uniform uses the low 24 bits. Keep both arithmetic steps in float32.
            words = np.random.RandomState(fit).randint(0, 2**32, (128,9), dtype=np.uint32)
            unit = (words % 2**24).astype(np.float32) * 2.**-24
            initial = unit * np.float32(2/3) - np.float32(1/3)
            for arm in ("center","script"):
                with np.load(folder/f"{arm}-{fit}.npz") as params:
                    matched += (params["arr_0"] == initial).sum(0)
        print(folder, "exact matches to initialization by column, out of 1280", matched)


if __name__ == "__main__":
    main()
