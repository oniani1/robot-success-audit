"""What happens after first success if the robot lets go (finishes) vs keeps holding?

For each task and layout the official scripted expert runs until the first step
with info["success"] (t*). The episode is then continued three ways, all to the
500-step horizon:
  expert   the scripted expert keeps acting (what imitation data contains)
  hold     hand frozen (dx=dy=dz=0), gripper command kept at the expert's last value
  release  gripper opened for 15 steps in place, hand raised 40 steps (+z, gripper open), then idle open
Recorded per variant: success at step 500, fraction of steps t*..500 with success,
500-step return, object position/target distance at the end.

Usage: python finish_test.py OUT.csv task1,task2,... [n_layouts] [seed]
"""
import csv
import sys

import numpy as np


def variant_action(name, k_after, last_grip):
    if name == "hold":
        return np.array([0, 0, 0, last_grip], dtype=np.float32)
    if name == "release":
        if k_after < 15:
            return np.array([0, 0, 0, -1], dtype=np.float32)
        if k_after < 55:
            return np.array([0, 0, 1, -1], dtype=np.float32)
        return np.array([0, 0, 0, -1], dtype=np.float32)
    raise ValueError(name)


def rollout(env, pol, task, variant, t_star=None):
    obs, _ = env.reset()
    succ = np.zeros(500, dtype=bool)
    rew = np.zeros(500)
    objp = np.zeros((500, 3))
    last_grip = 0.0
    for k in range(500):
        if variant == "expert" or t_star is None or k < t_star:
            a = pol.get_action(obs)
            last_grip = float(a[3])
        else:
            a = variant_action(variant, k - t_star, last_grip)
        obs, r, term, trunc, info = env.step(a)
        succ[k] = bool(info["success"])
        rew[k] = float(r)
        objp[k] = obs[4:7]
    return succ, rew, objp


def run(task, n, seed):
    import metaworld
    from metaworld.policies import ENV_POLICY_MAP
    mt = metaworld.MT1(task, seed=seed)
    env = mt.train_classes[task]()
    rows = []
    for i, t in enumerate(mt.train_tasks[:n]):
        env.set_task(t)
        pol = ENV_POLICY_MAP[task]()
        succ, rew, objp = rollout(env, pol, task, "expert")
        tgt = np.array(env._target_pos, dtype=float)
        if not succ.any():
            rows.append(dict(task=task, seed=seed, idx=i, variant="expert", t_star=-1, succ_final=int(succ[-1]),
                             frac_after=0.0, ret=float(rew.sum()), ret_after=0.0,
                             obj_end_x=objp[-1, 0], obj_end_y=objp[-1, 1], obj_end_z=objp[-1, 2],
                             tgt_x=tgt[0], tgt_y=tgt[1], tgt_z=tgt[2], dist_end=float(np.linalg.norm(objp[-1] - tgt)),
                             rew_at_tstar=float("nan"), rew_end=float(rew[-1])))
            continue
        t_star = int(np.argmax(succ)) + 1  # number of expert steps taken when success first holds
        for variant in ("expert", "hold", "release"):
            if variant == "expert":
                s, r, p = succ, rew, objp
            else:
                env.set_task(t)
                pol = ENV_POLICY_MAP[task]()
                s, r, p = rollout(env, pol, task, variant, t_star=t_star)
            rows.append(dict(task=task, seed=seed, idx=i, variant=variant, t_star=t_star, succ_final=int(s[-1]),
                             frac_after=float(s[t_star - 1:].mean()), ret=float(r.sum()), ret_after=float(r[t_star:].sum()),
                             obj_end_x=p[-1, 0], obj_end_y=p[-1, 1], obj_end_z=p[-1, 2],
                             tgt_x=tgt[0], tgt_y=tgt[1], tgt_z=tgt[2], dist_end=float(np.linalg.norm(p[-1] - tgt)),
                             rew_at_tstar=float(r[t_star - 1]), rew_end=float(r[-1])))
    env.close()
    return rows


def main():
    out = sys.argv[1]
    tasks = sys.argv[2].split(",")
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 7
    w = None
    with open(out, "w", newline="") as f:
        for task in tasks:
            rows = run(task, n, seed)
            if w is None:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
            w.writerows(rows)
            f.flush()
            for v in ("expert", "hold", "release"):
                rr = [r for r in rows if r["variant"] == v]
                if rr:
                    print(f"{task:26s} {v:8s} n={len(rr):3d} final={np.mean([r['succ_final'] for r in rr]):.2f} "
                          f"frac_after={np.mean([r['frac_after'] for r in rr]):.2f} ret={np.mean([r['ret'] for r in rr]):7.1f} "
                          f"ret_after={np.mean([r['ret_after'] for r in rr]):7.1f} dist_end={np.median([r['dist_end'] for r in rr]):.3f}", flush=True)


if __name__ == "__main__":
    main()
