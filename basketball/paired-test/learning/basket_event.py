"""Candidate diagnostic for Meta-World Basketball v3. Input positions in meters."""
import math


def basket_step(positions, hoop_xy):
    """Return the first confirmed exit index or None. Include the reset at index 0."""
    x0, y0 = hoop_xy
    previous = None
    above = pending = False
    for step, (x, y, z) in enumerate(positions):
        if not all(math.isfinite(v) for v in (x, y, z, x0, y0)):
            raise ValueError("nonfinite trajectory")
        if previous is not None:
            a, b, h = previous
            if z >= h:
                pending = False
            if above and h > .249 >= z:
                f = (h - .249) / (h - z)
                pending = math.hypot(a + f*(x-a) - x0, b + f*(y-b) - y0) < .010
            if pending and z < .208:
                return step
        above |= z > .290
        previous = x, y, z
    return None


if __name__ == "__main__":
    import csv
    from pathlib import Path
    import numpy as np
    root = Path(__file__).resolve().parents[1]
    for folder, field, n in [("learn-review","traces",1500),("holdout-check","obs",1000)]:
        review = root/folder
        with (review/"episodes.csv").open() as f:
            labels = {(r["source"],r["fit"],r["seed"],int(r["task"])):r for r in csv.DictReader(f)}
        assert len(labels)==n
        decisions = []
        for source,fit,seed in sorted({key[:3] for key in labels}):
            with np.load(review/"cache"/f"{source}-{fit}-{seed}.npz") as data:
                for i,(start,trace) in enumerate(zip(data["starts"],data[field],strict=True)):
                    step = basket_step(trace[:,:3],start[-3:-1])
                    r = labels[source,fit,seed,i]
                    assert (step or 0) == int(r["exit10"])
                    assert (step is not None) == bool(int(r["through"]))
                    decisions.append(step is not None)
        assert len(decisions)==n
        print(folder,sum(decisions),"passes in",n,"episodes. All agree.")
