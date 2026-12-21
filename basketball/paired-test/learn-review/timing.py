"""Exploratory paired clock intervention, 200-step window only."""
from replay import CACHE, KEYS, NAME, ProcessPoolExecutor, metaworld, np, predict, weights
from analyze import descents
import csv


def freeze(key):
    label, fit, seed = key
    net = weights(label,fit)
    bench = metaworld.MT1(NAME,seed=seed)
    env = bench.train_classes[NAME]()
    with np.load(CACHE/f"center-{fit}-{seed}.npz") as f:
        original = f["traces"][:,:201]
    rows = []
    for i, task in enumerate(bench.train_tasks):
        env.set_task(task)
        o, _ = env.reset(seed=seed+i)
        p = np.empty((201,3))
        p[0] = o[4:7]
        success = False
        for t in range(200):
            o, _, term, trunc, info = env.step(predict(net,o,min(t,120)))
            assert not term and not trunc and not env._did_see_sim_exception
            success |= bool(info["success"])
            p[t+1] = o[4:7]
        assert np.array_equal(p[:122], original[i,:122,:3])
        def crossed(xyz):
            return int(any(descents(xyz - [*o[-3:-1],0],.249)[1] < 10))
        rows.append(dict(fit=fit,seed=seed,task=i,normal=int(original[i,:,4].any()),
                         frozen=int(success),normal_cross=crossed(original[i,:,:3]),frozen_cross=crossed(p)))
    env.close()
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        rows = [r for group in pool.map(freeze,[k for k in KEYS if k[0]=="center"]) for r in group]
    with open("clock.csv","w",newline="") as f:
        writer = csv.DictWriter(f,rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for fit in [*range(5),None]:
        print(fit,{k:sum(r[k] for r in rows if fit is None or r["fit"]==fit)
                   for k in ("normal","frozen","normal_cross","frozen_cross")})
