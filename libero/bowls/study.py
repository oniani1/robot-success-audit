import csv
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from model import SOURCE, XML, mj, model


def states(side, demo):
    path = SOURCE / side / str(demo)
    assert path.with_suffix(".xml").read_bytes() == XML
    with np.load(path.with_suffix(".npz")) as a:
        s = a["states"]
        assert np.allclose(np.diff(s[:, 0]), .05)
        for key in ("dones", "rewards"):
            assert (a[key][:-1] == 0).all() and a[key][-1] == 1
    assert s[0, 11] < s[0, 18]
    return s


class Scene:
    def __init__(self, m, side):
        self.m, self.d = m, mj.MjData(m)
        assert (m.nq, m.nv, m.nu, m.na) == (44, 39, 9, 0)
        assert m.opt.timestep == .002 and m.opt.integrator == mj.mjtIntegrator.mjINT_EULER
        self.top, self.base = [m.body(f"akita_black_bowl_{n}_main").id
                               for n in ((1, 2) if side == "left" else (2, 1))]
        self.tray = m.body("wooden_tray_1_main").id
        self.site = m.site("wooden_tray_1_contain_region").id
        self.weight = -m.opt.gravity[2] * sum(m.body_mass[[self.top, self.base]])
        self.base_q = m.jnt_qposadr[m.body_jntadr[self.base]]
        self.bowl = {self.top, self.base}
        self.robot = {i for i in range(m.nbody) if m.body(i).name.startswith(("gripper", "robot"))}
        self.names = [m.geom(i).name for i in range(m.ngeom)]
        self.ids = list(map(int, m.geom_bodyid))
        self.pairs = [(i, j) for i, a in enumerate(self.ids) if a in self.bowl
                      for j, b in enumerate(self.ids) if b == self.tray
                      if m.geom_contype[i] and m.geom_contype[j]]
        assert len(self.pairs) == 2 * 40 * 15

    def restore(self, s):
        m, d = self.m, self.d
        mj.mj_resetData(m, d)
        d.time = s[0]
        d.qpos[:] = s[1:45]
        d.qvel[:] = s[45:]

    def inspect(self, forces=False):
        m, d = self.m, self.d
        delta = d.xpos[self.top] - d.xpos[self.base]
        xy = np.linalg.norm(delta[:2])
        x = d.xpos[self.base] - d.site_xpos[self.site]
        r = abs(d.site_xmat[self.site].reshape(3, 3) @ m.site_size[self.site])
        inside = (x < r).all() and (x > -r - [0, 0, .01]).all()
        stack, tray, robot, other = False, set(), set(), set()
        load = 0.
        for k, (i, j) in enumerate(d.contact.geom):
            a, b = self.ids[i], self.ids[j]
            if a not in self.bowl and b not in self.bowl:
                continue
            if a in self.bowl and b in self.bowl:
                stack = True
                continue
            external = j if a in self.bowl else i
            body = self.ids[external]
            if body == self.tray:
                tray.add(self.names[external].split("_")[-1])
                if forces:
                    f = np.empty(6)
                    mj.mj_contactForce(m, d, k, f)
                    # Contact frame rows are world axes. Positive acts on geom 2.
                    load += (1 if b in self.bowl else -1) * (f[:3] @ d.contact[k].frame[2::3])
            elif body in self.robot:
                robot.add(self.names[external].removeprefix("gripper0_").removesuffix("_collision"))
            else:
                other.add(self.names[external] or m.body(body).name or f"geom{external}")
        on = stack and delta[2] >= 0 and xy < .03
        return dict(goal=int(on and inside), on=int(on), inside=int(inside),
                    xy_mm=round(xy*1000, 3), dz_mm=round(delta[2]*1000, 3),
                    tray=" ".join(sorted(tray)), robot=" ".join(sorted(robot)),
                    other=" ".join(sorted(other)), tray_weight=load/self.weight)

    def saved(self, s):
        self.restore(s)
        mj.mj_fwdPosition(self.m, self.d)
        row = self.inspect()
        del row["tray_weight"]
        row["gap_mm"] = "" if row["tray"] else round(1000 * min(
            mj.mj_geomDistance(self.m, self.d, i, j, .6, None) for i, j in self.pairs), 5)
        return row

    def run(self, s, initial, mode, capture=None, seconds=1):
        m, d = self.m, self.d
        self.restore(s)
        if mode == "away":
            d.qpos[:9] = initial[1:10]
            d.qvel[:9] = 0
        target = d.qpos[:7].copy()
        history = []
        stop = 500*seconds
        for k in range(stop+1):
            mj.mj_step1(m, d)
            if mode == "away":
                bodies = m.geom_bodyid[d.contact.geom]
                assert not (self.robot.intersection(bodies[(bodies == self.top).any(axis=1) |
                                                           (bodies == self.base).any(axis=1) |
                                                           (bodies == self.tray).any(axis=1)].flat))
            d.ctrl[:7] = d.qfrc_bias[:7] + 1600*(target - d.qpos[:7]) - 160*d.qvel[:7]
            d.ctrl[7:] = (.04, -.04)
            if mode == "ramp" and k < 100:
                d.ctrl[7:] = s[8:10] + (d.ctrl[7:] - s[8:10]) * (k / 100)
            if capture and k in capture:
                capture[k] = d.qpos.copy()
            if k == stop:
                mj.mj_forward(m, d)
            else:
                mj.mj_step2(m, d)
            if k % 25 == 0 or k >= stop-100:
                row = self.inspect(forces=k >= stop-100)
                row["z"] = d.xpos[self.base, 2]
                history.append(row)
        assert not d.warning.number.any() and abs(d.time-s[0]-seconds) < 1e-8
        tail = history[-101:]
        samples = history[:-101] + tail[::25]
        end = tail[-1]
        return dict(goals_50ms="".join(str(x["goal"]) for x in samples),
                    first_tray_ms=next((50*i for i, x in enumerate(samples) if x["tray"]), ""),
                    end_goal=end["goal"], end_on=end["on"], end_inside=end["inside"],
                    end_xy_mm=end["xy_mm"], end_dz_mm=end["dz_mm"],
                    drop_mm=round(1000*(s[1+self.base_q+2]-end["z"]), 3),
                    end_tray=end["tray"], end_robot=end["robot"],
                    tail_goal_n=sum(x["goal"] for x in tail),
                    tail_tray_n=sum(bool(x["tray"]) for x in tail),
                    tail_robot_n=sum(bool(x["robot"]) for x in tail),
                    tail_other_n=sum(bool(x["other"]) for x in tail),
                    tail_tray_weight=round(np.mean([x["tray_weight"] for x in tail]), 5),
                    tail_z_range_mm=round(1000*np.ptp([x["z"] for x in tail]), 4))


def side_trials(side):
    scene = Scene(model(), side)
    rows, frames = [], []
    for demo in range(50):
        s = states(side, demo)
        scene.restore(s[0])
        mj.mj_fwdPosition(scene.m, scene.d)
        assert "living_room_table_col" in scene.inspect()["other"]
        start = None
        any_tray = False
        for i, state in enumerate(s):
            scene.restore(state)
            mj.mj_fwdPosition(scene.m, scene.d)
            x = scene.inspect()
            any_tray |= bool(x["tray"])
            if x["goal"] and start is None:
                start = i
        assert start is not None
        saved = {i: scene.saved(s[i]) for i in sorted({start, *range(len(s)-11, len(s))})}
        for i, x in saved.items():
            frames.append(dict(side=side, demo=demo, frame=i, **x))
        last = list(saved.values())[-11:]
        for when, i in (("first", start), ("final", len(s)-1)):
            for mode in ("away", "open"):
                out = scene.run(s[i], s[0], mode)
                assert int(out["goals_50ms"][0]) == saved[i]["goal"]
                rows.append(dict(side=side, demo=demo, when=when, frame=i, mode=mode,
                                 never_tray=int(not any_tray), last11_goals=sum(x["goal"] for x in last),
                                 last11_min_gap_mm=min(x["gap_mm"] for x in last) if not any_tray else "",
                                 **saved[i], **out))
        if demo % 10 == 0:
            print(side, demo, flush=True)
    return rows, frames


if __name__ == "__main__":
    if not (SOURCE / "left/0.npz").exists():
        raise FileNotFoundError(SOURCE)
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(side_trials, ("left", "right")))
    for j, name in enumerate(("trials", "saved")):
        with open(name+".csv", "w", newline="") as f:
            w = csv.DictWriter(f, results[0][j][0])
            w.writeheader()
            for result in results:
                w.writerows(result[j])
