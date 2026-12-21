# Does a LIBERO bowl stack survive release?

18 December 2026 · LIBERO-90 Living Room Scene 4 · 50 released demonstrations in each direction · 22,505 saved states

**Early credit is common. Persistent failure depends on how the hand leaves.** At first reconstructed success all 100 stacks touched the robot and 98 had no bowl–tray contact. At the last saved sample, 99 passed. **All 99 reached a hand-free, tray-supported goal after one second with the robot moved away.** Two briefly lost the goal at 20 Hz. These data support a timing objection. They give little reason to call the accepted endings false positives.

## Original poses and controls

| Contact of either bowl at the saved sample | First pass | Accepted final |
|---|---:|---:|
| Robot only | 98 | 22 |
| Tray only | 0 | 22 |
| Both | 2 | 54 |
| Neither | 0 | 1 |

At first pass the 98 separated stacks had a median 37.55 mm gap, measured over 1,200 collision-box pairs per pose. In 16 demonstrations neither bowl touched the tray at any saved sample. In 15 of these the final 11 samples all pass, spanning 0.50 s. Nine also maintain >5 mm minimum clearance. All 99 samples in those nine windows have robot contact, including finger meshes missed by a pads-only test. Separation rules out direct tray support at those instants.

**Same-task controls.** With the robot away, those nine accepted endings dropped a median 12.87 mm at the lower bowl origin, against 0.30 mm for all 22 tray-only endings. Both groups reached support in every case. The groups have different starting conditions. Each intervention pair uses the same recorded state.

**Contact can include impacts.** At the original 22 tray-only poses, [forward dynamics](controls.py) with reset controls estimated instantaneous tray force from 0.083 to 3.862 times stack weight. We checked the force sum against the two free joints' vertical constraint forces. Seven [controls](controls.csv) had both 90–110% load and base vertical speed below 1 mm/s. Their median drop was 0.000 mm. These are model estimates at saved positions and velocities. The demonstrations lack force logs.

## New continuations

| Start and intervention | Goal at 1 s | Every 50 ms including start | Supported throughout final 200 ms¹ |
|---|---:|---:|---:|
| First pass, robot away | 96/100 | 72/100 | 96/100 |
| First pass, open | 100/100 | 74/100 | 97/100 |
| Accepted final, robot away | 99/99 | 97/99 | 99/99 |
| Accepted final, open | 99/99 | 98/99 | 47/99 |

¹ Require goal and bowl–tray contact, zero bowl contact with robot or other objects at every 2 ms sample from 0.8 through 1 s, and mean upward tray force within 90–110% of the two bowls’ weight. Sum world-z components of MuJoCo contact forces acting on the bowls. This diagnostic measures support of the pair. Opening alone left 51/99 accepted endings with some robot contact in that window. Even 5/22 tray-only controls acquired contact. Holding the arm in place can interfere.

* Moving the robot away at first pass lost left 38 and 46 and right 21 and 23 at both 1 and 3 s. The first two reversed vertical order. In right 21 the bowl origins separated laterally by 84.19 mm at 1 s. Right 23 lost tray containment as well. With direct opening all four passed at 3 s, three still touching a finger.
* Ramping the opening target over 200 ms from first pass gave 98/100 goals at 1 s, 95/100 supported. Its two misses were different demos, left 49 and right 2. Both exceeded the 30 mm lateral cutoff by under 2 mm. No first-pass loss replicated across all interventions.
* Left 11 frame 217 fails the saved reconstruction despite a terminal reward. Both continuations pass at 1 s. It stays in the CSV and outside the accepted-final denominator.

## Article frames

Clean 1200 × 800 MuJoCo renders in [frames](frames). `saved` uses recorded positions. `open` and `away` show each simulated branch one second later. Custom cameras show visual meshes. Gaps use collision boxes. These are reconstructed views, separate from the dataset's camera observations.

* Left 41 [first pass 188](frames/left41_f188_saved.png) · [final 198](frames/left41_f198_saved.png) · [after opening](frames/left41_f198_open.png). Both pads touch at all 11 passes. Minimum clearance 10.713 mm. From frame 198 the base drops 12.348 mm after opening, with no loss at 20 Hz. Compare [left 0 final 205](frames/left0_f205_saved.png) and [after opening](frames/left0_f205_open.png).
* Right 21 [first pass 205](frames/right21_f205_saved.png) · [open, finger still touching](frames/right21_f205_open.png) · [away, stack lost](frames/right21_f205_away.png). The latter is a counterfactual stress test. The human demonstration continued.
* Right 23 [first pass 203](frames/right23_f203_saved.png) · [open](frames/right23_f203_open.png) · [away, bowls on table](frames/right23_f203_away.png). Waiting until frame 213 before withdrawing the robot kept the stack on the tray.

## Method and scope

[Left goal][L] · [left data][LD] · [right goal][R] · [right data][RD]. Reconstructed [On and In][P] require bowl contact, correct height order, horizontal distance <30 mm and the lower bowl origin inside the [tray site][S]. [Site contact always passes][O]. [Evaluation latches success][E]. [Export][D] pairs saved states with actions and sets terminal labels mechanically. All 100 demonstrations have reward and done only on their last row. First pass here is the earliest saved match, with no full environment or policy replay.

[model.py](model.py) resolves paths for the identical embedded XML from all demos using pinned LIBERO and [robosuite 1.4.0][B] assets. All meshes, inertias, collision filters, gravity, actuators and solver settings retained. [study.py](study.py) restores time, positions and velocities in MuJoCo 3.3.0. Both arms of the experiment use [2 ms Euler steps][M], no external forces, bias compensation plus joint PD toward the starting arm angles (1600, 160), original actuator limits and finger targets +40/−40 mm.

* **Open** starts with the recorded robot state. The direct command steps to full opening. The ramp varies the target linearly from the saved finger positions.
* **Away** replaces only the robot's nine coordinates with that demo's frame-zero values and zeros only robot velocities. Check no robot contact with either bowl or tray every step. This instantaneous withdrawal preserves object momentum and eliminates finger interactions. It is a diagnostic intervention, physically different from opening.

Unknown generating assets and engine build, absent controller and warm-start state, and unobserved contacts between saved samples limit replay fidelity. Commands here are experimental. The result concerns two selected expert tasks. It cannot estimate policy error rates or establish intent. Whether “place” requires release is a semantic judgment. Reporting time to independent support separately preserves the distinction.

**Prior work.** The sibling [audit](../libero/README.md) and [check](../libero-check/README.md) established sampled separation. [LIBERO #149](https://github.com/Lifelong-Robot-Learning/LIBERO/issues/149) reports early placement and [#157](https://github.com/Lifelong-Robot-Learning/LIBERO/issues/157) already tests release on Spatial. [SimAudit](https://arxiv.org/abs/2611.25179v1) studies checker disagreement and [contact artifact research](https://arxiv.org/abs/2610.41857v1) studies simulation-induced failures. No priority claim.

## Reproduce in PowerShell

Run from this directory with the existing read-only `../libero/cache/{left,right}` XML and NPZ pairs, NumPy 2.4.6, MuJoCo 3.3.0 and Pillow for frames. First run caches about 250 MB locally including the SHA-256 checked wheel used only for assets.

```powershell
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = "1"
$env:TEMP = $env:TMP = $env:XDG_CACHE_HOME = (New-Item -Force -ItemType Directory .cache).FullName
../.venv/Scripts/python.exe -B model.py
../.venv/Scripts/python.exe -B study.py
../.venv/Scripts/python.exe -B controls.py
../.venv/Scripts/python.exe -B sensitivity.py
../.venv/Scripts/python.exe -B report.py
../.venv/Scripts/python.exe -B frames.py
```

[saved.csv](saved.csv) records first and final 11 poses, deduplicated. [trials.csv](trials.csv) contains 400 paired runs. [sensitivity.csv](sensitivity.csv) contains 100 ramps and eight 3 s checks. Zero-based indices. Unsuffixed goal and contact fields describe saved poses. Blank contact means none, blank gap means contact. `goals_50ms` starts at time zero. `first_tray_ms` is the first sampled touch, blank if unseen. `tail_*` covers 101 physics samples including the endpoint. Positive drop is down. `tray_weight` is a ratio to stack weight.

[L]: https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/libero/bddl_files/libero_90/LIVING_ROOM_SCENE4_stack_the_left_bowl_on_the_right_bowl_and_place_them_in_the_tray.bddl
[R]: https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/libero/bddl_files/libero_90/LIVING_ROOM_SCENE4_stack_the_right_bowl_on_the_left_bowl_and_place_them_in_the_tray.bddl
[LD]: https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/blob/f13aa24a3da8c43c7225569f28c562979fa0e35a/libero_90/LIVING_ROOM_SCENE4_stack_the_left_bowl_on_the_right_bowl_and_place_them_in_the_tray_demo.hdf5
[RD]: https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/blob/f13aa24a3da8c43c7225569f28c562979fa0e35a/libero_90/LIVING_ROOM_SCENE4_stack_the_right_bowl_on_the_left_bowl_and_place_them_in_the_tray_demo.hdf5
[P]: https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/libero/envs/predicates/base_predicates.py#L58-L65
[S]: https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/libero/envs/objects/site_object.py#L35-L57
[O]: https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/libero/envs/object_states/base_object_states.py#L78-L176
[E]: https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/lifelong/metric.py#L130-L155
[D]: https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/scripts/create_dataset.py#L165-L231
[B]: https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/requirements.txt#L10
[M]: https://mujoco.readthedocs.io/en/3.3.0/programming/simulation.html#simulation-loop
