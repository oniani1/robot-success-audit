# Figures

The scene images are offscreen MuJoCo 3.3.0 renders (`mujoco.Renderer`, 1200 × 900 px per frame) of the stock Meta-World v3 scenes. There is no AI imagery and no image editing beyond placing frames side by side with matplotlib titles.

- **Lighting:** the scene's own lights, materials and textures are unchanged.
- **Camera:** a free camera (`mjCAMERA_FREE`), not one of the scene cameras.
  - Lever Pull: looks at the lever axle (+0, −0.02, −0.02 m), distance 1.05 m, azimuth 180°, elevation −12°. This puts the lever's plane of rotation (y–z) roughly edge-on.
  - Button Press: looks at the box position + (0, −0.13, 0) m, distance 0.42 m, azimuth 0°, elevation −8° (side view of the press axis).
- **Posed frames:** two panels are kinematic poses, not simulated states, and are labelled "posed".
  - Lever at its declared stop, q = +1.57 rad (`fig1` panel b).
  - Button at its stop, q = −0.060 m (`fig3` panel a).

  For these the joint value is written to `qpos`, `mj_forward` is called, the frame is rendered and the state is restored.
- **All other frames:** the official scripted expert (`metaworld.policies`), MT1 seed 7 task 0. One exception: `fig1` panel e uses task 1.

| File | What it shows | Raw data |
|---|---|---|
| `fig1_lever_pull.png` | Lever Pull: reset; posed at the declared stop (down, success 0); expert at first success (up, 84° past the stop); expert at step 500; layout 1 wound to −301° | `raw/lever_frame*.png`, `raw/lever_frames.json`, `raw/lever_spin_layout1*` |
| `fig2_lever_trace.png` | Lever joint angle vs step with the declared range and the success band | `raw/lever_trace.csv` |
| `fig3_button_press.png` | Button Press: posed at the stop (obj_to_target 33 mm > 20 mm, success 0); expert at first success; expert at step 500 | `raw/button_frame*.png`, `raw/button_frames.json`, `raw/button_trace.csv` |
| `fig4_stiff_limit_success.png` | Expert any-step success, as shipped vs with only the object-joint limit stiffened (100 layouts per bar) | `fig4_stiff_limit_success.csv` (includes final-step success and the halved-timestep condition) |

Regenerate with:
- `python scripts/render_lever_button.py figures/raw` (project venv);
- `python scripts/render_lever_spin.py figures/raw 1` (project venv);
- `python -I scripts/make_figures.py figures out` (plotting venv with matplotlib).

No video was made.
