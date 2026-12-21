"""Verify training pairs and the archive, without fitting or loading study code."""
from replay import CACHE, NAME, ROOT, np, predict, weights
from metaworld.policies import ENV_POLICY_MAP
from pathlib import Path
import hashlib
import h5py
import sys
from importlib.metadata import version


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def load(label):
    with np.load(ROOT / f"{label}-data.npz") as f:
        x, u = f["x"], f["a"]
    assert x.shape == (50,500,39) and u.shape == (50,500,4)
    assert np.isfinite(x).all() and np.max(abs(u)) <= 1
    assert np.array_equal(x[:,1:,18:36], x[:,:-1,:18])
    assert (x[:,:,36:] == x[:,:1,36:]).all()
    return x,u


def layout(x):
    return x[:,[4,5,36,37]]


if __name__ == "__main__":
    print(sys.version, {k:version(k) for k in ("numpy","mujoco","gymnasium","metaworld","h5py")})
    archive = Path("../traces/expert.hdf5")
    assert sha(archive) == "a2b56ecd2a39d794500b0a15ce86a5b12c39f35a147652c9e41fc59928e7a0df"
    inputs = [archive, ROOT/"design.md", ROOT/"evaluation.csv", *sorted(ROOT.glob("*.py")),
              *sorted(ROOT.glob("*.npz")), Path("../basketball-check/audit.py")]
    Path("inputs.sha256").write_text("".join(f"{sha(p)}  {p.as_posix()}\n" for p in inputs))
    x,u = load("script")
    y,v = load("center")
    z,w = load("minari")
    with h5py.File(archive,"r") as h:
        positives = 0
        for i in range(50):
            episode = h[f"episode_{i}"]
            assert np.array_equal(z[i], episode["observations"][:-1])
            assert np.array_equal(w[i], episode["actions"][:].clip(-1,1))
            positives += int(10 in episode["rewards"][:])
        print("Archive episodes reaching 10", positives)
    print("Minari/script max start difference",abs(x[:,0]-z[:,0]).max(),
          "max layout difference", abs(layout(x[:,0])-layout(z[:,0])).max())
    print("Matching clipped action vectors, whole action sequences", (u==w).all(2).sum(), (u==w).all((1,2)).sum())
    starts = np.vstack([np.load(CACHE/f"script-0-{s}.npz")["starts"] for s in (9017,9018)])
    test = layout(starts)
    for train in (x, y, z):
        configs = layout(train[:,0])
        assert len(np.unique(np.vstack((configs,test)), axis=0)) == 150
        print("Min joint ball/goal xy distance (mm)", np.linalg.norm(configs[:,None]-test,axis=2).min()*1000)
    hits = []
    for i in range(50):
        policy = ENV_POLICY_MAP[NAME]()
        assert np.array_equal(u[i], [policy.get_action(o).clip(-1,1) for o in x[i]])
        for data in (x,y):
            p = data[i,:,4:7]-data[i,:,36:]
            p[:,2] = (data[i,:,6]-.3)*2
            n = int(np.flatnonzero(np.linalg.norm(p,axis=1) <= .08)[0])
            assert n > 0 and n+60 < 500
            if data is x:
                hits.append(n)
            assert n == hits[-1]
        assert np.array_equal(x[i,:n+1],y[i,:n+1])
        assert np.array_equal(u[i,:n],v[i,:n]) and not np.array_equal(u[i,n],v[i,n])
        target = y[i,n:n+60,-3:] + [0.,0.,.108]
        assert np.array_equal(v[i,n:n+60,:3],np.clip(12*(target-y[i,n:n+60,4:7]),-1,1))
        assert (v[i,n:n+60,3]==.6).all() and (v[i,n+60:]==[0,0,0,-1]).all()
    print("First success min/median/max, prefix, suffix",np.percentile(hits,[0,50,100]),sum(hits),25000-sum(hits))
    print("Different targets", (u!=v).any(2).sum())
    for fit in range(5):
        a,b = [weights(label,fit) for label in ("script","center")]
        delta = [np.max(abs(predict(a,o,t)-predict(b,o,t))) for i,n in enumerate(hits)
                 for t,o in enumerate(x[i,:n])]
        print(fit,"shared prefix action max-norm differences, min/median/max",np.percentile(delta,[0,50,100]))
