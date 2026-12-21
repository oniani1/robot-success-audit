"""Where is the pin, how deep must the peg go, and can the pin be reached any other way?

Uses gym-aloha 0.1.1's own insertion XML (identical to ACT 742c753 apart from a trailing newline) and calls
gym-aloha's InsertionTask.get_reward on the posed physics, so "reward" below is the benchmark's own function.
Static probes pose the peg kinematically and run mj_forward (collision detection only). Dynamic probes step
the real model. Arms stay at START_ARM_POSE, far from the objects (no arm contacts are present in any probe;
asserted).

Usage: python -I geometry_probe.py OUT_JSON
"""
import json
import sys

import numpy as np
from dm_control import mujoco as dm_mujoco
from gym_aloha.constants import ASSETS_DIR, START_ARM_POSE
from gym_aloha.tasks.sim import InsertionTask
import mujoco

OUT = sys.argv[1]
physics = dm_mujoco.Physics.from_xml_path(str(ASSETS_DIR / 'bimanual_viperx_insertion.xml'))
m, d = physics.model.ptr, physics.data.ptr
task = InsertionTask()
names = [physics.model.id2name(i, 'geom') for i in range(m.ngeom)]
PEG, PIN = names.index('red_peg'), names.index('pin')
WALLS = [names.index(f'socket-{k}') for k in range(1, 5)]
ARMS = {i for i, n in enumerate(names) if n and n.startswith('vx300s_')}
PEG_Q, SOCK_Q = 16, 23  # qpos addresses of the two free joints
report = {}

# --- 1. geometry as compiled -------------------------------------------------------------------------
geo = {}
for g in ['red_peg', 'pin'] + [f'socket-{k}' for k in range(1, 5)]:
    i = names.index(g)
    geo[g] = dict(type=int(m.geom_type[i]), body=physics.model.id2name(int(m.geom_bodyid[i]), 'body'),
                  pos_in_body=m.geom_pos[i].round(4).tolist(), half_size=m.geom_size[i].round(4).tolist(),
                  margin=float(m.geom_margin[i]), gap=float(m.geom_gap[i]),
                  solimp=m.geom_solimp[i].round(4).tolist(), solref=m.geom_solref[i].round(4).tolist(),
                  contype=int(m.geom_contype[i]), conaffinity=int(m.geom_conaffinity[i]))
report['compiled_geoms'] = geo
report['timestep_s'] = float(m.opt.timestep)
report['mujoco_version'] = mujoco.__version__
pin_half_len = float(m.geom_size[PIN][0])
tube_half_len = float(m.geom_size[WALLS[0]][0])
report['derived'] = dict(
    tube_length_mm=2000 * tube_half_len, pin_length_mm=2000 * pin_half_len,
    pin_recess_from_each_mouth_mm=1000 * (tube_half_len - pin_half_len),
    tube_inner_clear_mm=2000 * (float(m.geom_pos[WALLS[2]][1]) - float(m.geom_size[WALLS[2]][1])),
    peg_cross_section_mm=[2000 * float(m.geom_size[PEG][1]), 2000 * float(m.geom_size[PEG][2])],
    pin_cross_section_mm=[2000 * float(m.geom_size[PIN][1]), 2000 * float(m.geom_size[PIN][2])],
    peg_length_mm=2000 * float(m.geom_size[PEG][0]),
    note='socket body = 4 plates forming a square tube open at both ends along its local x; pin is a box '
         'centred in the tube; MuJoCo never collides geoms of the same body, so pin-wall contacts do not exist')

S = np.array([0.0, 0.5, 0.25])   # socket centre, in the air, away from both arms


def yaw_quat(theta):
    return np.array([np.cos(theta / 2), 0, 0, np.sin(theta / 2)])


def pose(peg_pos, peg_quat, sock_pos=S, sock_quat=(1, 0, 0, 0)):
    physics.data.qpos[:16] = START_ARM_POSE
    physics.data.qpos[PEG_Q:PEG_Q + 3] = peg_pos
    physics.data.qpos[PEG_Q + 3:PEG_Q + 7] = peg_quat
    physics.data.qpos[SOCK_Q:SOCK_Q + 3] = sock_pos
    physics.data.qpos[SOCK_Q + 3:SOCK_Q + 7] = sock_quat
    physics.data.qvel[:] = 0
    physics.forward()


def contacts():
    out = dict(pin_ordered=False, pin_any=False, pin_dist=None, wall_dist=None, arms=False, order=set())
    for c in d.contact[:d.ncon]:
        a, b = int(c.geom1), int(c.geom2)
        if {a, b} & ARMS and {a, b} & ({PEG, PIN} | set(WALLS)):
            out['arms'] = True
        if {a, b} == {PEG, PIN}:
            out['pin_any'] = True
            out['pin_ordered'] |= (a == PEG)
            out['order'].add((names[a], names[b]))
            out['pin_dist'] = c.dist if out['pin_dist'] is None else min(out['pin_dist'], c.dist)
        if PEG in (a, b) and ({a, b} & set(WALLS)):
            out['wall_dist'] = c.dist if out['wall_dist'] is None else min(out['wall_dist'], c.dist)
    return out


# --- 2. axial insertion: depth needed for first pin contact --------------------------------------------
# peg axis along the tube axis, entering through the +x mouth; delta = how far the peg tip is past the mouth
def first_contact_depth(dy=0.0, dz=0.0, step=0.00005):
    for delta in np.arange(0.0, 0.03, step):
        tip_x = S[0] + tube_half_len - delta
        pose([tip_x + 0.06, S[1] + dy, S[2] + dz], [1, 0, 0, 0])
        c = contacts()
        assert not c['arms']
        if c['pin_any']:
            return float(delta), c
    return None, None


axial = []
for dy in (-0.008, -0.004, 0.0, 0.004, 0.008):
    for dz in (-0.008, 0.0, 0.008):
        delta, c = first_contact_depth(dy, dz)
        axial.append(dict(dy_mm=dy * 1000, dz_mm=dz * 1000, first_pin_contact_depth_mm=round(delta * 1000, 3),
                          reward=int(task.get_reward(physics)), pin_ordered=c['pin_ordered'],
                          wall_contact=c['wall_dist'] is not None, order=sorted(c['order'])))
report['axial_first_pin_contact'] = axial

# entering through the other (-x) mouth: is the ordered pair still (red_peg, pin)?
pose([S[0] - tube_half_len + 0.0201 - 0.06, S[1], S[2]], [1, 0, 0, 0])
c = contacts()
report['enter_from_minus_x_mouth'] = dict(pin_any=c['pin_any'], pin_ordered=c['pin_ordered'],
                                          reward=int(task.get_reward(physics)), order=sorted(c['order']))

# --- 3. tilted peg: largest yaw at which a peg corner touches the pin with no wall contact ---------------
tilt = []
for deg in range(0, 61, 2):
    th = np.radians(deg)
    u = np.array([np.cos(th), np.sin(th), 0.0])     # from the leading end-face centre toward the peg centre
    found = None
    for y0 in np.arange(-0.018, 0.0181, 0.0005):
        for delta in np.arange(0.019, 0.04, 0.0005):
            tip = np.array([S[0] + tube_half_len - delta, S[1] + y0, S[2]])
            pose(tip + 0.06 * u, yaw_quat(th))
            c = contacts()
            if c['pin_any'] and c['wall_dist'] is None:
                found = dict(y0_mm=round(y0 * 1000, 2), centreline_tip_depth_mm=round(delta * 1000, 2),
                             reward=int(task.get_reward(physics)))
                break
        if found:
            break
    tilt.append(dict(yaw_deg=deg, pin_without_wall_contact=found))
report['tilted_peg'] = tilt
ok = [t['yaw_deg'] for t in tilt if t['pin_without_wall_contact']]
report['tilted_peg_max_yaw_deg'] = max(ok) if ok else None

# --- 4. through the side wall (static): penetration needed before the pin is in contact -----------------
wall = []
outer = S[1] + float(m.geom_pos[WALLS[2]][1]) + float(m.geom_size[WALLS[2]][1])   # outer face of socket-3
for p in np.arange(0.0, 0.0161, 0.0005):
    pose([S[0], outer + 0.01 - p, S[2]], [1, 0, 0, 0])
    c = contacts()
    wall.append(dict(penetration_into_wall_mm=round(p * 1000, 2), pin_contact=c['pin_any'],
                     reward=int(task.get_reward(physics))))
report['through_wall_static'] = wall
report['through_wall_first_pin_mm'] = next((w['penetration_into_wall_mm'] for w in wall if w['pin_contact']), None)


# --- 5. through the side wall (dynamic): squeeze and impact, gravity off ------------------------------
DOF_PEG = 16  # qvel address of the peg free joint (16 arm dofs before it)
assert m.jnt_dofadr[m.body_jntadr[physics.model.name2id('peg', 'body')]] == DOF_PEG


def dynamic(force=0.0, speed=0.0, gap=0.0, seconds=0.5):
    with physics.reset_context():
        pose([S[0], outer + 0.01 + gap, S[2]], [1, 0, 0, 0])
        physics.data.ctrl[:] = START_ARM_POSE
        physics.data.qvel[DOF_PEG + 1] = -speed     # free-joint dof order: vx, vy, vz, wx, wy, wz
    m.opt.gravity[:] = 0
    worst, pin = 0.0, False
    for _ in range(int(seconds / m.opt.timestep)):
        physics.data.xfrc_applied[:] = 0
        physics.named.data.xfrc_applied['peg', 1] = -force
        physics.named.data.xfrc_applied['socket', 1] = force
        physics.step()
        c = contacts()
        pin |= c['pin_any']
        if c['wall_dist'] is not None:
            worst = min(worst, c['wall_dist'])
    m.opt.gravity[:] = [0, 0, -9.81]
    return dict(force_N=force, speed_m_s=speed, max_wall_penetration_mm=round(-worst * 1000, 4), pin_contact=pin)


report['through_wall_squeeze'] = [dynamic(force=f) for f in (1, 10, 100, 1000, 10000)]
report['through_wall_impact'] = [dynamic(speed=v, gap=0.02) for v in (0.5, 1, 2, 5, 10, 20)]

json.dump(report, open(OUT, 'w'), indent=1, default=str)
print(json.dumps({k: report[k] for k in ('derived', 'tilted_peg_max_yaw_deg', 'through_wall_first_pin_mm',
                                         'through_wall_squeeze', 'through_wall_impact',
                                         'enter_from_minus_x_mouth')}, indent=1, default=str))
for a in axial:
    print(a)
