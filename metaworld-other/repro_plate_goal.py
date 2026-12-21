"""Show that the plate-slide-side goal cabinet stays put while the scored target moves (metaworld 3.1.2).

plate-slide-v3 is the correct reference. plate-slide-back-v3 is printed for contrast: its plate starts inside
the cabinet, so a fixed cabinet is intended there even though it runs the same no-op xpos write.
"""
import metaworld
import numpy as np

for name in ("plate-slide-v3", "plate-slide-side-v3", "plate-slide-back-v3"):
    bench = metaworld.MT1(name, seed=0)
    env = bench.train_classes[name]()
    fixture, target = [], []
    for task in bench.train_tasks[:10]:
        env.set_task(task)
        env.reset()
        env.step(np.zeros(4))
        fixture.append(env.data.body("puck_goal").xpos[:2].copy())
        target.append(env._target_pos[:2].copy())
    env.close()
    fixture, target = np.array(fixture), np.array(target)
    print(f"{name:22s} fixture spread (mm) {np.ptp(fixture, 0) * 1000}  "
          f"scored target spread (mm) {np.ptp(target, 0) * 1000}  "
          f"max fixture-target gap (mm) {np.linalg.norm(fixture - target, axis=1).max() * 1000:.1f}")
