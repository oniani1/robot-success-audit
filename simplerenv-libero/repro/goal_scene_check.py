"""Do the 10 LIBERO-Goal tasks share one scene (objects, fixtures, regions, state layout)?"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import libero_shim as L  # noqa: E402
import libero.libero.envs.bddl_utils as B  # noqa: E402

ref = None
for t in L.suite_tasks("libero_goal"):
    p = B.robosuite_parse_problem(t["bddl"])
    init = L.load_init_states(t["init"])
    sig = dict(objects=p["objects"], fixtures=p["fixtures"],
               regions={k: (v["target"], v["ranges"], v["yaw_rotation"]) for k, v in p["regions"].items()})
    if ref is None:
        ref = sig
    same = {k: json.dumps(sig[k], sort_keys=True) == json.dumps(ref[k], sort_keys=True) for k in sig}
    print(t["index"], t["name"][:45], init.shape, same, p["initial_state"])
