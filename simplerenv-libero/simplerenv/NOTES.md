# SimplerEnv (ManiSkill2_real2sim) Bridge success-predicate audit

Question: can SimplerEnv's success checks certify behaviour that does not do the instructed task?
Tasks: carrot on plate, spoon on towel, eggplant in basket, green block on yellow block (WidowX, visual matching).

## Install outcome

- Pinned commits (cloned to `<data>\downloads\vla-sims\simpler\SimplerEnv`):
  - SimplerEnv `eddb5690749a1e34267807c0f7b5eede323918d7` (2026-09-30, "pin transformers<5")
  - ManiSkill2_real2sim `ef7a4d4fdf4b69f2c2154db5b15b9ac8dfe10682` (2024-10-18). This is both SimplerEnv's submodule pin and main HEAD.
- Native Windows: not possible. uv reports "sapien==2.2.2 has no wheels with a matching platform tag (e.g., win_amd64)". On PyPI, sapien 2.1.0–2.2.2 ship only manylinux2014_x86_64 wheels.
- WSL2 (Ubuntu 24.04), uv 0.12.3 (Linux binary in `tools/`), managed CPython 3.10.20:
  - venv: `<data>\envs\vla-sims-simpler\linux-py310`
  - installed: numpy 1.24.4, sapien 2.2.2, gymnasium 0.29.1, scipy 1.15.3, mani-skill2-real2sim 0.5.3 (-e), simpler-env 0.0.1 (-e), setuptools 69.5.1 (sapien imports pkg_resources)
  - full list: `linux-py310-freeze.txt`. Install took about 15 min because of slow 9p I/O. Scripts are `tools/wsl_install*.sh`.
- Rendering does not work. SAPIEN 2.2 fails with `vk::PhysicalDevice::createDeviceUnique: ErrorExtensionNotPresent` because WSL2 offers only lavapipe; `offscreen_only=True` fails the same way. `headless_simpler.py` therefore stubs the renderer at runtime, skips cameras and lights, and uses `obs_mode=state_dict`.
  - Unchanged code: evaluate(), the PhysX scene, assets, controllers, reset/settle, TimeLimit. No repo file was edited.
  - Consequence: no figures.
- Not run: `audit_official_loop.py`. It drives the unmodified `run_maniskill2_eval_single_episode` with scripted models. Importing it needs matplotlib (`simpler_env/utils/visualization.py:6`), which the minimal install lacks, and the time box ended. The loop semantics below are therefore from the source. The episode verdicts here apply the same rule: `terminated` at the TimeLimit step.

## How the official loop scores an episode (static, exact)

- `maniskill2_evaluator.py:110` loops `while not (predicted_terminated or truncated)`. `done` (success) does **not** stop the episode.
- `:126` sets `success = "success" if done else "failure"`, overwritten every step; `:172` returns it.
  - So the verdict is the success flag at the **last executed step**. That step is the TimeLimit step (60 steps; eggplant 120; `scripts/octo_bridge.sh`) or the step at which the model emits terminate.
- Octo never terminates (`octo_model.py:240`), so it is scored on the last step only.
- RT-1/RT-1-X pass terminate through (`rt1_model.py:225`), so any state that is momentarily successful when RT-1 stops is credited.
- `simple_inference_visual_matching_prepackaged_envs.py:96-122` uses the same rule.
- The env side:
  - `sapien_env.py:552-554` calls get_info → evaluate() every step.
  - `:579-580` sets terminated = bool(success).
  - success is not latched. `episode_stats["src_on_target"]` is overwritten each step (`put_on_in_scene.py:125`).

## Findings

Each finding gives its numeric evidence, the code location at the pinned commit, and its novelty status.

**F1. Success is credited while the object is still clamped in the gripper, including hovering with an air gap.**
- Code:
  - `success = src_on_target` (`put_on_in_scene.py:121`), with no gripper-open or release term.
  - The contact clause ignores the target and **all robot links** (`:98-100`) and is enabled only for carrot and stack.
  - It is forced off for spoon (`:276-278`) and eggplant (`:452-455`, which also sets `z_flag_required_offset=0.06`).
- Behaviour tested (`audit_hover.py` → `hover_episodes.csv`): grasp → carry → hold, never release, on all 24 official episode ids per task, through `env.step`.
- 'hover' results:

  | Task | Success while still grasped | Air gap (median) |
  |---|---|---|
  | Carrot | 24/24 | 1.03 cm |
  | Stack | 24/24 | 1.38 cm |
  | Spoon | 21/24 | 1.68 cm |
  | Eggplant | 24/24 | 4.30 cm (AABB) |

  - Total: **93/96**. Spoon ep 0 and 6 exceeded the z window by under 0.6 mm, and in ep 12 the spoon slipped.
  - Contacts at the last step are finger links only.
- 'press' (object pressed onto the target, still clamped): 24, 23, 24, 24 out of 24.
- Mechanism (`audit_counterfactual.py` → `counterfactual.csv`, 16 final states, carrot and stack):
  - Clause as shipped: True in all 16.
  - Same clause with robot links not ignored: False in all 16.
  - The ManiSkill3 port's clause (source–target contact force > 0.05 N; haosulab/ManiSkill@62ff3a5 `bridge_dataset_eval/base_env.py`) rejects hover (0.0 N) but still passes press-while-grasped (9.3–18.5 N).
- Novelty: qualitatively ALREADY-DOCUMENTED.
  - Issue #113 (stack "hovers", acknowledged as "I didn't check gripper open").
  - Issue #129 ("success before releasing"). The maintainer's reply suggests turning on `success_require_src_completely_on_target`. That flag is already on for carrot and stack, is hard-coded off for spoon and eggplant, and does not help because robot links are ignored.
  - The per-task rates and the mechanism are NEW-QUANTIFICATION.

**F2. Spoon lying on the table beside the towel, not touching it, counts as "on the towel".**
- Code: xy test is a circle of radius |half-diagonal of the target bbox| + 3 mm (`:84-87`). The z test only needs source COM above target COM and no more than tol above (`:88-91`). The spoon task has no contact clause.
- Evidence (`audit_resting.py` → `resting.csv`): spoon dropped 2 mm outside the towel edge, settled for 2 s, touching only `arena`. **4/8 placements** report `success=True`: COM 6.66–6.77 cm from the towel COM against a 7.37 cm threshold, with no footprint overlap.
  - Same test, controls: carrot fails (table contact rejected), stack fails (xy).
- Novelty: NEW.

**F3. Carrot held beside the plate, never above it, counts as "on the plate".**
- Evidence (`audit_beside_held.py` → `beside_held.csv`): carrot held 2.8 mm above the table, with its nearest point 0.41 cm outside the plate rim (plate radius 5.51 cm, COM distance 7.53 cm). **24/24 successes.**
- Novelty: NEW.

**F4. The acceptance region extends well past the target, below and above.**
- Code: the xy and z tests above; poses are COM poses (`move_near_in_scene.py:342-354`).
- Evidence (`audit_geometry.py` → `geometry.csv`): the source COM may lie up to this far outside the target footprint, and the bottom may hover up to this high:

  | Task | COM outside footprint | Max hover gap |
  |---|---|---|
  | Carrot | 2.5 cm | 1.6 cm |
  | Spoon | 2.2–2.5 cm | 2.3 cm |
  | Eggplant | 1.3–3.7 cm | 4.8 cm |
  | Stack | 0.9 cm (cube half-width 1.5 cm) | 2.0 cm |

  - The lower z bound is only `offset_z > 0` (accepted from +0.5 mm).
- Novelty: NEW.
- Not reproduced: issue #113's claim that the eggplant counts at "the edge of the rack". In the drop grid (`eggplant_grid.csv`), all 59 of 225 credited drops touch the basket plane.

**F5. No consecutive-success requirement.**
- Code: `success` is per step (`:121`). The 5-step `consecutive_grasp` counter (`:67-73`) feeds only stats.
- The shipped metric script uses the single-step `is_src_obj_grasped` for "grasp" success (`tools/calc_metrics_evaluation_videos.py:930-931`, consecutive variant commented out).
- Evidence: first success at steps 29–38, then held.
- Novelty: NEW (minor).

**F6. Minor bug: the world bbox rotates the size vector instead of computing an AABB.**
- Code: `move_near_in_scene.py:333-340`.
- Evidence: eggplant plane z-extent = **−0.0141**, carrot z 0.0279 instead of 0.038. Both tighten the z window.
- Novelty: NEW (minor).

## Novelty search (all queries logged in `novelty/`)

- GitHub, full dumps:
  - SimplerEnv: 118 issues and 18 PRs.
  - ManiSkill2_real2sim: 3 issues and 1 PR.
  - Scanned with 31 regexes (`grep_issues.py` → `grep_issues_out.txt`).
- GitHub, targeted queries (`gh_queries_log.txt`):
  - 30 `gh search issues --repo … --include-prs` queries.
  - 24 `gh issue/pr list --state all --search` queries.
- Relevant hits:
  - #113 and #129: hover and pre-release success (F1).
  - #63: maintainer says "evaluate()… matches the real eval criterion".
  - #138: video-name-derived metrics.
  - No PR changes evaluate().
- Web searches (4):
  1. `SimplerEnv success criteria gripper hover object still grasped counted as success`
  2. `"SimplerEnv" "success" bounding box "src_on_target" OR "z_flag" OR "success_require_src_completely_on_target"`
  3. `SimplerEnv WidowX "put spoon on towel" success check flaw OR loophole OR "false positive"`
  4. `SimplerEnv success checker audit Bridge tasks eggplant basket stack cube … "phantom success"`
  - These turned up nothing on the predicate. arXiv 2612.07087 only notes final-step scoring.
- Papers:
  - Jiang et al. 2606.04233:
    - SimplerEnv probe scores 0.0%.
    - Significance: 19.7%.
    - Stack variants.
    - Scripted demos reach 94.8%; they "include terminal open/place padding".
    - No predicate audit.
  - SimAudit 2611.25179: does not mention SimplerEnv. Same defect taxonomy (held / transient / early termination) on other benchmarks.
  - Chen et al. 2609.37771: does not cover SimplerEnv (it audits 7 other benchmarks).

## Files

- Scripts: `headless_simpler.py`, `runner.py`, `run_wsl.sh`, `audit_common.py`, `scripted.py`, `probe_headless.py`, `audit_geometry.py`, `audit_resting.py`, `audit_hover.py`, `audit_beside_held.py`, `audit_counterfactual.py`
- Not run: `audit_official_loop.py`
- Install probes: `smoke_test.py`, `test_renderer.py`
- Data: the CSVs listed above
- Run logs: `logs/`
