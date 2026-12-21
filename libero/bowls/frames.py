from pathlib import Path

from PIL import Image

from study import Scene, mj, model, states

out = Path("frames")
out.mkdir(exist_ok=True)
m = model()
m.vis.global_.offwidth = 1200
m.vis.global_.offheight = 800
opt = mj.MjvOption()
opt.geomgroup[0] = 0
opt.sitegroup[:] = 0
camera = mj.MjvCamera()
camera.type = mj.mjtCamera.mjCAMERA_FREE
camera.distance = .30
camera.azimuth = 128
camera.elevation = -28

with mj.Renderer(m, height=800, width=1200) as renderer:
    for side, demo, frame in (("left", 41, 198), ("left", 0, 205), ("left", 41, 188),
                              ("right", 21, 205), ("right", 23, 203)):
        camera.distance = .30 if frame == 198 or demo == 0 else .46
        camera.elevation = -28 if side == "left" else -49
        camera.azimuth = 128 if side == "left" else 225
        scene = Scene(m, side)
        d = scene.d
        s = states(side, demo)
        pose = s[frame, 1:45].copy()
        camera.lookat[:] = pose[scene.base_q:scene.base_q+3]
        camera.lookat[2] = .47
        if side == "right":
            camera.lookat[:] = (-.012, .235, .495)
        if demo == 23:
            camera.lookat[:] = (0, .39, .45)
            camera.distance = .68
            camera.azimuth = 195
            camera.elevation = -60
        images = {"saved": pose}
        for mode in ("open", "away"):
            result = {500: None}
            scene.run(s[frame], s[0], mode, result)
            images[mode] = result[500]
        for name, q in images.items():
            d.qpos[:] = q
            mj.mj_forward(m, d)
            print(side, demo, frame, name, d.xpos[[scene.top, scene.base, scene.tray]].round(3).tolist(), flush=True)
            renderer.update_scene(d, camera=camera, scene_option=opt)
            Image.fromarray(renderer.render()).save(out / f"{side}{demo}_f{frame}_{name}.png")

