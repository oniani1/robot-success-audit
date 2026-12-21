"""Smoke test: build the four prepackaged Bridge envs through the public simpler_env.make API, reset, step once."""
import sys
import time

T0 = time.time()
import numpy as np
import sapien

import simpler_env

print("python", sys.version.split()[0], "sapien", sapien.__version__, "numpy", np.__version__, "import %.1fs" % (time.time() - T0))
tasks = sys.argv[1:] or ["widowx_carrot_on_plate"]
for task in tasks:
    t0 = time.time()
    env = simpler_env.make(task)
    obs, info = env.reset(options={"obj_init_options": {"episode_id": 0}})
    t1 = time.time()
    obs, reward, terminated, truncated, info = env.step(np.zeros(7))
    t2 = time.time()
    u = env.unwrapped
    print(task, type(u).__name__, "instruction:", u.get_language_instruction())
    print("  make+reset %.1fs  step %.2fs" % (t1 - t0, t2 - t1))
    print("  image keys", list(obs["image"].keys()), "rgb shape", obs["image"]["3rd_view_camera"]["rgb"].shape)
    print("  info", {k: v for k, v in info.items() if k != "episode_stats"})
    print("  TimeLimit max_episode_steps", env.spec.max_episode_steps if env.spec else None)
    env.close()
