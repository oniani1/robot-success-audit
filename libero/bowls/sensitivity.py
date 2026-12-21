import csv
from study import Scene, model, states


if __name__ == "__main__":
    m = model()
    with open("trials.csv") as f:
        first = [x for x in csv.DictReader(f) if x["when"] == "first" and x["mode"] == "away"]
    with open("sensitivity.csv", "w", newline="") as f:
        writer = None
        for row in first:
            side, i, t = row["side"], int(row["demo"]), int(row["frame"])
            s = states(side, i)
            scene = Scene(m, side)
            tests = [("ramp", 1)]
            if not int(row["end_goal"]):
                tests.extend([("away", 3), ("open", 3)])
            for mode, seconds in tests:
                r = scene.run(s[t], s[0], mode, seconds=seconds)
                if mode == "away":
                    assert r["goals_50ms"].startswith(row["goals_50ms"])
                trial = dict(side=side, demo=i, frame=t, mode=mode, seconds=seconds, **r)
                if writer is None:
                    writer = csv.DictWriter(f, trial)
                    writer.writeheader()
                writer.writerow(trial)
