"""Stock batched stepping, checked against both 400 Hz logs at every control endpoint."""
import csv
import numpy as np
import mujoco as mj
import metaworld
from metaworld.policies import ENV_POLICY_MAP
from PIL import Image, ImageDraw, ImageFont

from audit import NAME, action

W, H = 440, 348
times = [*range(80, 97, 2), 97, *range(100, 121, 4), 140, 157, *range(158, 180), 250, 500]
font = ImageFont.truetype("segoeui.ttf", 17)
bold = ImageFont.truetype("segoeuib.ttf", 19)


def replay(mode, title, color, seed=42, idx=0):
    trace = None
    if seed == 42:
        with open(mode + '.csv') as file:
            trace = list(csv.DictReader(file))
    bench = metaworld.MT1(NAME, seed=seed)
    env = bench.train_classes[NAME]()
    env.set_task(bench.train_tasks[idx])
    obs, _ = env.reset(seed=seed + idx)
    policy = ENV_POLICY_MAP[NAME]()
    mid = env.data.body('hooplink').xpos.copy() - [0,0,.001]
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = mid + [0,0,.028]
    cam.distance, cam.elevation, cam.azimuth = .39, -10, 32
    opt = mj.MjvOption()
    opt.sitegroup[:] = 0
    frames = {}
    first = 0
    with mj.Renderer(env.model, height=H, width=W) as renderer:
        for t in range(1,501):
            a = action(policy, obs, mode, t-first if first else 0)
            obs,r,_,_,info = env.step(np.clip(a, -1., 1.))
            if not first and info['success']:
                first = t
            xyz = (obs[4:7] - mid)*1000
            if trace:
                row = trace[t*5]
                assert np.max(np.abs(xyz - [float(row[k]) for k in ('dx_mm','dy_mm','dz_mm')])) < .000001
                assert int(info['success']) == int(row['success']) and str(r) == row['reward']
                if t not in times:
                    continue
                held = min(float(row['left_N']), float(row['right_N'])) > 0
                label = 'Both pads' if held else ('Contact' if int(row['contact']) else 'Free')
            else:
                if t != 500:
                    continue
                forces = {}
                ball = env.model.geom('objGeom').id
                force = np.empty(6)
                for i,c in enumerate(env.data.contact):
                    if ball in c.geom and c.efc_address >= 0:
                        other = c.geom1 + c.geom2 - ball
                        name = env.model.body(env.model.geom_bodyid[other]).name
                        mj.mj_contactForce(env.model, env.data, i, force)
                        forces[name] = forces.get(name, 0.) + float(force[0])
                print(seed, idx, t, forces)
                assert r == 10 and obs[3] == 1 and forces['leftpad'] > 0 and forces['hooplink'] > 0
                assert 'rightpad' not in forces
                label = 'One pad + rim'
            renderer.update_scene(env.data, cam, scene_option=opt)
            frame = Image.new('RGB',(W,H+76),'#13202c')
            frame.paste(Image.fromarray(renderer.render()),(0,38))
            draw = ImageDraw.Draw(frame)
            draw.text((14,5), title, color, bold)
            draw.text((W-14,5), f'Step {t}', 'white', bold, anchor='ra')
            draw.text((14,H+45), f'{label}     z {xyz[2]:+.1f} mm', 'white', font)
            draw.text((W-14,H+45), f'Reward {r:.2f}', color, font, anchor='ra')
            frames[t] = frame
    env.close()
    return frames


expert = replay('script','Official expert','#8fd8ff')
drop = replay('center','Centered release','#79ebbb')
replay('release','Immediate release','#ffce79',2026,35)[500].save('rim.png')
sheet = Image.new('RGB',(W*3+8,(H+76)*2+4),'white')
for j, (frames, stamps) in enumerate([(expert,[97,172,500]),(drop,[169,172,175])]):
    for i,t in enumerate(stamps):
        sheet.paste(frames[t],(i*(W+4),j*(H+80)))
sheet.save('frames.png')
pairs = []
for t in times:
    pair = Image.new('RGB',(2*W+4,H+76),'white')
    pair.paste(expert[t],(0,0))
    pair.paste(drop[t],(W+4,0))
    pairs.append(pair)
pairs[0].save('replay.gif', save_all=True, append_images=pairs[1:], loop=0,
              duration=[1000 if t in (97,157,172,175,500) else 140 for t in times])
