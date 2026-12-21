"""Test stack separation for the entire recording and the final 11 states."""
from depth import mj, np, read, run


def check(task, i, demo):
    m, q = read(demo)
    d = mj.MjData(m)
    names = [m.geom(j).name for j in range(m.ngeom)]
    def group(prefix):
        return {j for j,name in enumerate(names) if name.startswith(prefix)}
    a, b = ("1", "2") if task=="left" else ("2","1")
    top, base = ["akita_black_bowl_"+x+"_" for x in (a,b)]
    upper, lower, tray = map(group, (top, base, "wooden_tray_1_"))
    both = upper | lower
    assert all(m.geom_type[k]==mj.mjtGeom.mjGEOM_BOX for k in both|tray)
    pads = {j for j,name in enumerate(names) if "_pad_collision" in name}
    assert len(pads)==2
    goal, touch, pinch, gaps = [], [], [], []
    for t,x in enumerate(q):
        d.qpos[:] = x
        mj.mj_fwdPosition(m,d)
        neighbors = {int(v) for u,v in d.contact.geom if u in both} | {int(u) for u,v in d.contact.geom if v in both}
        touch.append(bool(tray & neighbors))
        pinch.append(pads <= neighbors)
        delta = d.body(top+"main").xpos - d.body(base+"main").xpos
        region = d.site("wooden_tray_1_contain_region")
        extent = abs(region.xmat.reshape(3,3) @ m.site(region.id).size)
        pos = d.body(base+"main").xpos-region.xpos
        inside = (pos<extent).all() and (pos>-extent-[0,0,.01]).all()
        on = delta[2]>=0 and np.linalg.norm(delta[:2])<.03 and any(
            (u in upper and v in lower) or (v in upper and u in lower) for u,v in d.contact.geom)
        goal.append(on and inside)
        if t>=len(q)-11 and not any(touch):
            gaps.append(min(mj.mj_geomDistance(m,d,u,v,.3,None) for u in both for v in tray)*1000)
    if not goal[-1]:
        print(task,i,"miss at last state")
    sustained = not any(touch) and all(goal[-11:])
    if sustained:
        print(task,i,"last 11 start",len(q)-11,"both pads",all(pinch[-11:]),"gap mm",round(min(gaps),3))
    return [not touch[goal.index(True)],not any(touch),sustained,sustained and min(gaps)>5,goal[-1]]


for task in ("left","right"):
    print(task, np.sum(run(task,check),axis=0))
