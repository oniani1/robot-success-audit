import csv
from statistics import median
from collections import Counter


def group(r):
    if r["goal"] == "0":
        return "miss"
    if r["never_tray"] == "1" and r["last11_goals"] == "11" and float(r["last11_min_gap_mm"]) > 5:
        return "clear_gap"
    if r["tray"] and not r["robot"] and not r["other"]:
        return "tray_only"
    if r["tray"]:
        return "mixed"
    return "other_gap"


def supported(r):
    return (r["tail_goal_n"] == r["tail_tray_n"] == "101"
            and r["tail_robot_n"] == r["tail_other_n"] == "0"
            and .9 <= float(r["tail_tray_weight"]) <= 1.1)


if __name__ == "__main__":
    with open("trials.csv") as f:
        data = list(csv.DictReader(f))
    assert len(data) == 400
    for mode in ("away", "open"):
        for when in ("first", "final"):
            subset = [r for r in data if r["mode"] == mode and r["when"] == when]
            print(when, mode, "N, end goal, uninterrupted 20Hz, hand-free tail, supported, median drop mm")
            for name in ("accepted", "clear_gap", "tray_only", "mixed", "other_gap", "miss"):
                rows = [r for r in subset if (r["goal"] == "1" if name == "accepted" else group(r) == name)]
                if rows:
                    print(name, len(rows), sum(int(r["end_goal"]) for r in rows),
                          sum("0" not in r["goals_50ms"] for r in rows),
                          sum(r["tail_robot_n"] == "0" for r in rows), sum(map(supported, rows)),
                          round(median(float(r["drop_mm"]) for r in rows), 2))
            print("Losses", [(r["side"], r["demo"], r["end_on"], r["end_inside"], r["end_xy_mm"], r["end_robot"])
                              for r in subset if r["goal"] == "1" and r["end_goal"] == "0"])
            print("End robot", Counter(r["end_robot"] for r in subset))
            print("Saved bowl contacts (tray, robot)", Counter((bool(r["tray"]), bool(r["robot"])) for r in subset))
    with open("sensitivity.csv") as f:
        extra = list(csv.DictReader(f))
    ramp = [x for x in extra if x["mode"] == "ramp"]
    print("ramp, N, end goal, supported", len(ramp), sum(int(x["end_goal"]) for x in ramp), sum(map(supported, ramp)))
    print("ramp losses or longer checks", [(x["side"], x["demo"], x["mode"], x["end_goal"])
                                          for x in extra if x["seconds"] == "3" or x["end_goal"] == "0"])
