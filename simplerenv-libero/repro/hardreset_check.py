"""F3 under the evaluation default hard_reset=True (OffScreenRenderEnv-like construction minus cameras):
same init state, three seeds -> fixture and object positions."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import libero_shim as L  # noqa: E402

t = L.suite_tasks("libero_spatial")[9]
env = L.ControlEnv(bddl_file_name=t["bddl"], has_offscreen_renderer=False, use_camera_obs=False)  # hard_reset default
E = env.env
inits = L.load_init_states(t["init"])
print("hard_reset =", E.hard_reset)
for seed in (0, 7, 7):
    env.seed(seed)
    env.reset()
    env.set_init_state(inits[0])
    cab = E.sim.data.body_xpos[E.obj_body_id["wooden_cabinet_1"]]
    stove = E.sim.data.body_xpos[E.obj_body_id["flat_stove_1"]]
    bowl = E.sim.data.body_xpos[E.obj_body_id["akita_black_bowl_1"]]
    print(f"seed {seed}: cabinet {np.round(cab, 4)} stove {np.round(stove, 4)} bowl {np.round(bowl, 4)}")
env.close()
