import csv

from study import Scene, mj, model, states


m = model()
with open("trials.csv") as f:
    controls = [r for r in csv.DictReader(f) if r["when"] == "final" and r["mode"] == "away"
                and r["goal"] == "1" and r["tray"] and not r["robot"] and not r["other"]]

with open("controls.csv", "w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["side", "demo", "frame", "tray", "saved_tray_weight", "base_vz_mm_s"])
    for row in controls:
        side, i, t = row["side"], int(row["demo"]), int(row["frame"])
        scene = Scene(m, side)
        scene.restore(states(side, i)[t])
        d = scene.d
        mj.mj_forward(m, d)
        x = scene.inspect(forces=True)
        assert x["goal"] and x["tray"] == row["tray"] and not x["robot"] and not x["other"]
        # Internal bowl contacts cancel in the combined vertical constraint force.
        vertical = [m.jnt_dofadr[m.body_jntadr[b]] + 2 for b in (scene.top, scene.base)]
        assert abs(sum(d.qfrc_constraint[vertical]) - x["tray_weight"]*scene.weight) < 1e-7
        out.writerow([side, i, t, x["tray"], round(x["tray_weight"], 5), round(1000*d.qvel[vertical[1]], 4)])
