"""Which SAPIEN 2.2 renderer configurations can be created on this WSL2 + lavapipe setup."""
import time

T0 = time.time()
import sapien.core as sapien

print("import %.1fs" % (time.time() - T0))
for kwargs in [dict(offscreen_only=True), dict(offscreen_only=True, device="cpu"), dict(offscreen_only=True, culling="none")]:
    try:
        r = sapien.SapienRenderer(**kwargs)
        print("OK", kwargs)
        engine = sapien.Engine()
        engine.set_renderer(r)
        scene = engine.create_scene()
        scene.add_ground(0)
        scene.set_ambient_light([0.5, 0.5, 0.5])
        cam = scene.add_camera("c", 64, 48, 1.0, 0.01, 10)
        cam.set_pose(sapien.Pose([-1, 0, 0.5]))
        scene.step()
        scene.update_render()
        cam.take_picture()
        rgba = cam.get_float_texture("Color")
        print("  picture", rgba.shape, float(rgba.mean()))
        break
    except Exception as e:  # noqa: BLE001
        print("FAIL", kwargs, type(e).__name__, e)
