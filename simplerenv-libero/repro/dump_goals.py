"""List every task's goal predicates, init relations and regions (no simulation)."""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import libero_shim as L  # noqa: E402
import libero.libero.envs.bddl_utils as B  # noqa: E402

out = []
pred_count = collections.Counter()
for s in L.SUITES:
    for t in L.suite_tasks(s):
        p = B.robosuite_parse_problem(t["bddl"])
        for g in p["goal_state"]:
            pred_count[g[0]] += 1
        out.append(dict(suite=s, index=t["index"], name=t["name"], language=" ".join(p["language_instruction"]),
                        problem=p["problem_name"], goal=p["goal_state"], init=p["initial_state"],
                        regions={k: v["ranges"] for k, v in p["regions"].items()}))
dst = sys.argv[1]
with open(dst, "w") as f:
    json.dump(out, f, indent=1)
print(pred_count)
for o in out:
    print(o["suite"], o["index"], o["name"][:70], "|", o["goal"])
