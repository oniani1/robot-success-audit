"""Claim 4: an independent passage detector built from compiled rim geometry and 2.5 ms ticks.

A basket (my definition):
  1. the ball centre crosses the rim capsules' midplane downward between two ticks, at a point inside
     the ring of capsule axes (horizontal distance from the hoop axis < 44 mm);
  2. before that crossing the whole ball was above the whole rim at some tick
     (centre > midplane + ball radius + capsule radius + capsule tilt);
  3. after the crossing the whole ball goes below the whole rim without the centre coming back
     above the midplane;
  4. no robot geom (pads, claws, hand) touches the ball from the crossing tick to that exit tick.
Clean (geometric): additionally, from the last fully-above tick to the exit tick there is no contact
of any kind, the sphere-capsule clearance is never negative, and the centre descends at every tick.
Overlap: a basket whose minimum sphere-capsule clearance over that window is negative.

Tick flags come from sim.py: 1 rim capsule, 2 left pad, 4 right pad, 8 other robot geom, 16 other scene geom.
"""
import numpy as np

R_BALL = 0.03
R_CAP = 0.01
HALF = 0.016
# Capsule centres (relative to hooplink) and unit axes, from the compiled model (see out/geometry.json).
CAP_REL = np.array([[31, 32, -1], [0, 45, -1], [44, 0, -1], [-44, 0, -1], [0, -45, -1], [-31, 32, -1],
                    [-31, -32, -1], [31, -32, -1]], float) / 1000
ABOVE = R_BALL + R_CAP + 0.00002  # capsule axes lie within +-0.013 mm of the midplane
RING = 0.044
ROBOT = 2 | 4 | 8


def capsule_axes():
    import mujoco as mj
    import metaworld
    b = metaworld.MT1("basketball-v3", seed=9017)
    env = b.train_classes["basketball-v3"]()
    env.set_task(b.train_tasks[0])
    env.reset()
    m, d = env.model, env.data
    hoop = m.body("hooplink").id
    caps = np.flatnonzero((m.geom_bodyid == hoop) & (m.geom_type == mj.mjtGeom.mjGEOM_CAPSULE))
    rel = d.geom_xpos[caps] - d.body("hooplink").xpos
    axes = d.geom_xmat[caps].reshape(-1, 3, 3)[:, :, 2].copy()
    env.close()
    assert np.allclose(rel, CAP_REL, atol=1e-9)
    return rel, axes


def clearance(p_rel, cap_rel, axes):
    """Sphere-capsule clearance (m) for ball centres relative to hooplink; negative = overlap."""
    disp = p_rel[:, None, :] - cap_rel[None]
    t = np.clip((disp * axes[None]).sum(-1), -HALF, HALF)
    return np.linalg.norm(disp - t[..., None] * axes[None], axis=-1).min(1) - R_BALL - R_CAP


def label(ticks, tflag, hoop, cap_rel, axes):
    """ticks: (2501,3) ball centres; hoop: hooplink xyz (z = 0.25). Returns a dict of labels."""
    rel = ticks - hoop
    z = rel[:, 2] + 0.001  # height above the capsule midplane (249 mm)
    xy = rel[:, :2]
    out = dict(down_any=0, basket=0, clean_geom=0, clean_4mm=0, overlap=0, assisted_before=0,
               min_clear_mm=np.nan, cross_r_mm=np.nan, cross_tick=-1, exit_tick=-1, nearest_cross_mm=np.inf)
    idx = np.flatnonzero((z[:-1] > 0) & (z[1:] <= 0))
    out["down_any"] = len(idx)
    for c in idx:
        f = z[c] / (z[c] - z[c + 1])
        p = xy[c] + f * (xy[c + 1] - xy[c])
        r = float(np.hypot(*p))
        out["nearest_cross_mm"] = min(out["nearest_cross_mm"], r * 1000)
        if r >= RING:
            continue
        before = np.flatnonzero(z[:c + 1] > ABOVE)
        after = np.flatnonzero(z[c + 1:] < -ABOVE)
        if not before.size or not after.size:
            continue
        a, e = int(before[-1]), int(c + 1 + after[0])
        if (z[c + 1:e + 1] > 0).any():
            continue  # came back up through the plane before getting fully below
        if (tflag[c:e + 1] & ROBOT).any():
            continue  # still being carried or pushed while passing the rim
        seg = np.vstack([rel[a:e + 1], np.r_[p, -0.001][None]])
        clear = clearance(seg, cap_rel, axes)
        descent = bool(np.all(np.diff(z[a:e + 1]) < 0))
        free = not tflag[a:e + 1].any()
        out.update(basket=1, cross_tick=int(c), exit_tick=int(e), cross_r_mm=r * 1000,
                   min_clear_mm=float(clear.min() * 1000),
                   overlap=int(clear.min() < 0),
                   clean_geom=int(free and descent and clear.min() >= 0),
                   clean_4mm=int(free and descent and np.hypot(*xy[a:e + 1].T).max() < 0.004),
                   assisted_before=int(bool((tflag[a:c] & ROBOT).any())))
        break  # first basket only
    return out
