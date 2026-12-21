"""Static + compiled audit of v2-era qpos indexing (the Basketball PR #476 bug class).

For every v2 env at Metaworld commit 04be337 (March 2023; also the TD-MPC2 pin):
  * which scene XML it loads, and which qpos indices its _set_obj_xyz writes
    (own override or the base class's qpos[9:12]);
  * the joint that actually owns those qpos addresses when the v2 XML is compiled
    (MuJoCo 3.3 compiler; joint order/addresses do not depend on engine version);
  * the same for the v3 XML/code in metaworld 3.1.2.
Run with -I: it reads third-party source files as text only (never imports them).

Usage: python -I v2_qpos_audit.py V2SRC_DIR V2ASSETS_DIR V3PKG_DIR OUT.csv
"""
import csv
import re
import sys
from pathlib import Path

import mujoco

ARM = ["right_j0", "right_j1", "right_j2", "right_j3", "right_j4", "right_j5", "right_j6", "r_close", "l_close"]


def qpos_owner(m):
    owner = {}
    for j in range(m.njnt):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or f"<{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.jnt_bodyid[j])}>"
        t = ["free", "ball", "slide", "hinge"][m.jnt_type[j]]
        n = {0: 7, 1: 4, 2: 1, 3: 1}[m.jnt_type[j]]
        for k in range(n):
            owner[int(m.jnt_qposadr[j]) + k] = f"{name}:{t}"
    return owner


def set_obj_indices(src):
    """qpos slice written by _set_obj_xyz in this source file (None if not overridden)."""
    m = re.search(r"def _set_obj_xyz\(self, pos[^)]*\)[^:]*:(.*?)(?=\n    def |\Z)", src, re.S)
    if not m:
        return None
    body = m.group(1)
    idx = re.findall(r"qpos\[([^\]]+)\]\s*=", body)
    return ";".join(idx)


def xml_name(src, tag):
    m = re.search(tag + r"\(\s*['\"]([^'\"]+)['\"]", src)
    return m.group(1) if m else None


def idx_list(spec, env_attrs=None):
    out = []
    for part in spec.split(";"):
        part = part.strip()
        if ":" in part:
            a, b = part.split(":")
            out += list(range(int(a), int(b)))
        elif part.isdigit():
            out.append(int(part))
        else:
            out.append(part)  # symbolic (e.g. self.door_angle_idx)
    return out


def main():
    v2src, v2assets, v3pkg, outp = map(Path, sys.argv[1:5])
    base_v2 = "9:12"
    rows = []
    for f in sorted(v2src.glob("sawyer_*_v2.py")):
        task = f.stem.replace("sawyer_", "").replace("_v2", "")
        src2 = f.read_text()
        x2 = xml_name(src2, "full_v2_path_for")
        s2 = set_obj_indices(src2) or base_v2 + " (base)"
        # v3 counterpart
        f3 = v3pkg / "envs" / f.name.replace("_v2", "_v3")
        src3 = f3.read_text() if f3.exists() else ""
        x3 = xml_name(src3, "full_V3_path_for")
        s3 = set_obj_indices(src3) or "9:12 (base)"
        uses = "_set_obj_xyz(" in src2.split("def _set_obj_xyz")[-1] or "_set_obj_xyz(" in src2
        own2 = own3 = {}
        nj2 = nj3 = None
        try:
            m2 = mujoco.MjModel.from_xml_path(str(v2assets / x2))
            own2 = qpos_owner(m2)
            nj2 = m2.nq
        except Exception as e:  # noqa: BLE001
            own2 = {"err": str(e)[:80]}
        try:
            m3 = mujoco.MjModel.from_xml_path(str(v3pkg / "assets" / x3))
            own3 = qpos_owner(m3)
            nj3 = m3.nq
        except Exception as e:  # noqa: BLE001
            own3 = {"err": str(e)[:80]}

        def owners(spec, own):
            spec = spec.replace(" (base)", "")
            res = []
            for i in idx_list(spec):
                res.append(f"{i}->{own.get(i, '?') if isinstance(i, int) else '?'}")
            return " ".join(res)

        o2 = owners(s2, own2)
        o3 = owners(s3, own3)
        hits_arm2 = any(a + ":" in o2 for a in ARM)
        hits_arm3 = any(a + ":" in o3 for a in ARM)
        calls = len(re.findall(r"self\._set_obj_xyz\(", src2))
        rows.append(dict(task=task, v2_xml=x2, v2_nq=nj2, v2_set_obj_xyz=s2, v2_owner=o2, v2_writes_arm=int(hits_arm2),
                         v2_calls_set_obj_xyz=calls, v3_xml=x3, v3_nq=nj3, v3_set_obj_xyz=s3, v3_owner=o3,
                         v3_writes_arm=int(hits_arm3),
                         v2_first_joints=" ".join(f"{k}:{own2[k]}" for k in sorted(k for k in own2 if isinstance(k, int))[:1]),
                         ))
    with open(outp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        flag = "ARM!" if r["v2_writes_arm"] else ""
        print(f"{r['task']:28s} calls={r['v2_calls_set_obj_xyz']} v2[{r['v2_set_obj_xyz']:12s}] {r['v2_owner'][:70]:70s} {flag}")
        if r["v3_writes_arm"]:
            print("    v3 ALSO writes arm:", r["v3_owner"])


if __name__ == "__main__":
    main()
