# What robot success rates actually count: evidence archive

The evidence behind the article "100% on the dunk test, zero dunks: what robot success rates actually count" (`article/article.md`). Every number we measured comes from a script and a table here. Numbers quoted from papers are cited in the article.

## Where each claim lives

| Article section | Folder | Start with |
|---|---|---|
| Basketball, published policies: TD-MPC2 and Sample Factory, 400 episodes with deterministic actions, plus sampled-action runs | `basketball/published-policies` | `REPORT.md`, `results.csv`, `runs/` |
| Basketball, the built-in scripted expert: 99/100 credited, 0 baskets | `basketball/expert` | `README.md`, `episodes.csv` |
| Basketball, the paired test: A copies the expert, B has an edited ending; 475 vs 476 credited, 0 vs 475 baskets; 437 without the clock input | `basketball/paired-test` | `learning/README.md`, `learning/summary.csv`, `holdout-check/` |
| Basketball, independent re-check: all 2,900 rollouts re-simulated, zone and rim geometry (260 and 249 mm) | `basketball/recheck` | `REPORT.md` |
| Basketball, the public training archive: 42 of 4,089 zone-reaching episodes put the ball through, median return 988 | `article/src/archive_data.py`, `article/data/archive_returns.csv` | |
| ManiSkill 3: success once vs success at end, Roll Ball demos, Lift Peg Upright | `maniskill` | `REPORT.md` |
| SimplerEnv: credit with the object still in the gripper, 93/96 | `simplerenv-libero/simplerenv` | `NOTES.md`, `hover_episodes.csv`, `counterfactual.csv` |
| robomimic and robosuite: ToolHang at 5%, Square's release test | `robomimic` | `REPORT.md` |
| Meta-World joint limits (Lever Pull, Button Press) and Dial Turn | `metaworld-other/discover` | `REPORT.md` |
| Meta-World Plate Slide Side | `metaworld-other` | `repro_plate_goal.py`, `breadth/REPORT.md` |
| Shadow Hand quaternion sign; FrankaKitchen's 0.3 tolerance | `gymnasium-robotics` | `REPORT.md` |
| ACT Transfer Cube | `act/transfer` | `REPORT.md` |
| ACT Insertion: the on-table gap, pin contact flicker | `act/insertion` | `REPORT.md` |
| LIBERO goal checks and stored initial states | `simplerenv-libero` | `REPORT.md` |
| LIBERO bowls: early credit, 96/100 settle | `libero/bowls` | `README.md` |
| Figures, clips and chart data | `article/src`, `article/data`, `article/media` | `data.py`, `figures2.py` |

## Layout and paths

The scripts were written in one working tree and are copied here by study. Their paths use two placeholders: `<project>` for that tree's root and `<data>` for a large-data folder (downloads, run outputs, renders). The original folders map to this archive as follows:

| Original | Here |
|---|---|
| `audit/published-policies` (run outputs from `<data>/runs`) | `basketball/published-policies` (`runs/`) |
| `basketball-check` | `basketball/expert` |
| `learning`, `holdout-check`, `learn-review` | `basketball/paired-test/…` |
| `audit/basketball` | `basketball/recheck` |
| `audit/discover/<area>` | `maniskill`, `simplerenv-libero`, `robomimic`, `gymnasium-robotics`, `metaworld-other/discover`, `act/insertion` |
| `audit/metaworld-breadth` | `metaworld-other/breadth` |
| `audit/act-transfer` | `act/transfer` |
| `libero-study`, `libero-check` | `libero/bowls`, `libero/check` |
| `x-article-v2/{data,media,src}` | `article/…` |

To run a script as written, restore the original folder names or adjust its paths.

## Versions and inputs not included

- **Meta-World** 3.1.2 (b9839f6) on MuJoCo 3.3.0.
- **TD-MPC2:** checkpoints `metaworld/mw-basketball-{1,2,3}.pt` from Hugging Face `nicklashansen/tdmpc2` @8fb2a82. They were run on a rebuild of the v2 scene they were trained on (`basketball/published-policies/v2shim.py`).
- **Sample Factory:** Hugging Face `qgallouedec/basketball-v2` @294a607.
- **Public training archive:** Hugging Face `ml-jku/meta-world` @80192a4, file `2M/basketball-v2.npz`, sha256 `2cdabaee538b47b0ee661d08d92cda0b47e660b2f55bcd5f7b293e078de3f7b6`.
- **ManiSkill** 3.0.1 on CPU physics, with the project's published PPO checkpoints and official demonstrations.
- **SimplerEnv** @eddb569 with ManiSkill2_real2sim @ef7a4d4, on the Linux build.
- **robosuite** 1.4.1 (c848ca8), **robomimic** 0.3.0 and MuJoCo 2.3.7, with robomimic's proficient-human datasets and model-zoo BC-RNN checkpoints.
- **Gymnasium-Robotics** 1.4.2, with the Minari D4RL kitchen datasets.
- **LeRobot ACT:** `lerobot/act_aloha_sim_transfer_cube_human` (9e93545) and `lerobot/act_aloha_sim_insertion_human` (33259aa), run in gym-aloha.
- **LIBERO**, under MuJoCo 2.3.7 and 3.2.7.

Not included:
- Checkpoints, datasets and benchmark assets: fetch them from their sources at the pins above.
- The per-step arrays of the published-policy runs. The run scripts regenerate them.
- The per-tick state cache that `basketball/recheck/scripts/recount.py` reads. The re-check scripts regenerate it.

## Media

- `article/media` holds the figures and clips as published.
- **Re-renders.** The two Basketball clips, the cover and the Lever Pull, Shadow Hand and Plate Slide Side stills are recorded simulator states re-rendered in Blender. Geometry and poses come from the simulator; colours, camera, the tile under each scene and the overlays are ours. The Blender toolkit isn't included.
- **Raw footage.** The original MuJoCo footage of both clips, and the raw Plate Slide Side frame, are in `article/media/raw`.
- **Rebuilding figures.** `article/src/figures2.py` rebuilds the figures. It needs the fonts Anybody and Atkinson Hyperlegible Next (both SIL Open Font License); install them first.

## How this was made

AI coding agents, including Anthropic's Claude Code, wrote most of the analysis code, ran the simulations and drafted the reports. Separate agents re-checked the results. This is internal replication, not external review.

## License

Code: MIT (`LICENSE`). Data, text, figures and clips: CC BY 4.0.
