"""Build the four Bridge envs physics-only, reset episode 0, print the success-relevant state."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import headless_simpler as hs  # noqa: E402

for key, env_id in hs.ENV_IDS.items():
    t = time.time()
    env = hs.make(env_id)
    obs, info = env.reset(options={"obj_init_options": {"episode_id": 0}})
    u = env.unwrapped
    t1 = time.time()
    ev = u.evaluate()
    print(f"== {key} {env_id}  make+reset {t1 - t:.1f}s  max_steps={env.spec.max_episode_steps}")
    print("   instruction:", u.get_language_instruction())
    print("   src", u.episode_source_obj.name, "com", np.round(u.source_obj_pose.p, 4), "actor", np.round(u.episode_source_obj.pose.p, 4))
    print("   tgt", u.episode_target_obj.name, "com", np.round(u.target_obj_pose.p, 4), "actor", np.round(u.episode_target_obj.pose.p, 4))
    print("   src bbox_world", np.round(u.episode_source_obj_bbox_world, 4), " tgt bbox_world", np.round(u.episode_target_obj_bbox_world, 4))
    print("   evaluate:", {k: v for k, v in ev.items() if k != "episode_stats"})
    print("   tcp", np.round(u.tcp.pose.p, 4), "qpos", np.round(u.agent.robot.get_qpos(), 3))
    print("   actors:", [a.name for a in u._scene.get_all_actors()])
    t2 = time.time()
    for _ in range(3):
        obs, rew, term, trunc, info = env.step(np.zeros(7))
    print(f"   3 steps {time.time() - t2:.2f}s  success={info['success']}")
    env.close()
