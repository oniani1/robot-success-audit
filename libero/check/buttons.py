"""Verify pinned inputs, rerun the existing checker, and test all isolated press words up to length seven."""
from collections import Counter
import hashlib
from itertools import product
import os
from pathlib import Path
import sys

import numpy as np

os.chdir("../rlbench")
sys.path.insert(0, str(Path.cwd()))
import audit as a


def cached(name, url):
    path = Path(".cache",name)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == a.HASHES[name]
    return path


a.fetch = cached
for prefix in a.PINS:
    cls, palette = a.load_task(prefix)
    records = [a.replay(cls,n) for n in a.HASHES if n.endswith(".pkl")]
    triples = [(r,q) for r,q in records if q is not None]
    print(a.PINS[prefix],len(records),Counter(r["split"] for r,q in triples),
          Counter(r["presses"] for r,q in triples),sum(r["contiguous"] for r,q in triples))
    samples = next(q for r,q in triples if r["split"]=="test" and r["episode"]=="21")
    a.enumerate_goals(cls,palette,samples)
    task = a.start(cls,samples[0])
    task.init_episode(17)
    n = passed = 0
    for k in range(1,8):
        for word in product((1,2,3),repeat=k):
            frames = samples[[j for x in word for j in (0,x)]]
            index = a.score(task,frames)
            it = iter(word)
            assert (index>=0) == all(x in it for x in (1,2,3))
            n += 1
            passed += index>=0
    print("words",n,"accepted",passed)
    metadata = Counter()
    for name in a.HASHES:
        if not name.endswith(".pkl"):
            continue
        with cached(name,None).open("rb") as file:
            demo = a.DemoReader(file).load()
        v = int(name.split("-")[2])
        metadata[demo.variation_number, demo.variation_number==v] += 1
        q = np.array([o.task_low_dim_state[[42,50,58]] for o in demo._observations])
        task = a.start(cls,q[0])
        task.init_episode(v)
        for frame in q:
            a.SceneIO.frame=frame
            task.step()
            ok,done=task.success()
            assert ok==done
            if done:
                break
        assert done
    print("saved id, same as path",metadata)
