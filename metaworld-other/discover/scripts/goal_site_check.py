"""Is the rendered goal marker where the scored target is? For every v3 task (MT1 seed 7, 5 layouts) after
reset and after one zero-action step: distance between each site named in _target_site_config (as positioned in
mjData after step()) and the position step() tried to write there (_target_pos)."""
import numpy as np
import metaworld

out = []
for task in sorted(metaworld.MT1.ENV_NAMES):
    mt = metaworld.MT1(task, seed=7)
    env = mt.train_classes[task]()
    worst = 0.0
    names = None
    for t in mt.train_tasks[:5]:
        env.set_task(t)
        env.reset()
        env.step(np.zeros(4, dtype=np.float32))
        cfg = env._target_site_config
        names = [n for n, _ in cfg]
        for n, p in cfg:
            worst = max(worst, float(np.linalg.norm(env.data.site(n).xpos - np.asarray(p)[:3])))
    out.append((task, names, worst))
    env.close()
for task, names, worst in out:
    flag = "  <-- marker not at target" if worst > 0.005 else ""
    print(f"{task:30s} sites={names} max |site - target| = {worst*1000:7.1f} mm{flag}")
