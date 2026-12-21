# 100% on the dunk test, zero dunks: what robot success rates actually count

*Published robot policies score 100% on Meta-World's Basketball without putting the ball through the hoop. We ran them past the moment they were scored, then read the success checks of seven more widely used benchmarks. In five, the check or the scoring rule doesn't match the task as described, sometimes in ways reported before. ACT and LIBERO largely held up.*

![A released TD-MPC2 checkpoint on Meta-World's Basketball task, re-rendered from the simulator's recorded states, in real time with no cuts. A close-up shows the gripper holding the ball inside a translucent violet zone above the hoop's dark ring; an inset shows the whole robot on its tile. A chip reads "Success flag: on" from step 48 to the end; another reads "Through the hoop: no" throughout.](media/01-tdmpc2.mp4)

*A released TD-MPC2 checkpoint, re-rendered from the simulator's recorded states. Real time, no cuts. Credited from step 48; TD-MPC2 scores the episode at step 201, the end of its 100 decisions, and we let it run on to step 500.*

This robot scores 100% on a task whose description says "Dunk the basketball into the basket." So do the other two released single-task checkpoints of the same agent, and so, with deterministic actions, does a published Sample Factory agent trained with a different algorithm. We ran 400 of their episodes to the end and watched the ball. It went through the hoop zero times.

None of them is broken. They do exactly what the reward pays for, and the success check counts it.

## What the success check asks for

[Meta-World](https://proceedings.mlr.press/v100/yu20a.html) is a suite of 50 simulated manipulation tasks. Basketball's [description](https://metaworld.farama.org/benchmark/task_descriptions/#basketball) asks for a dunk. The [code that awards success](https://github.com/Farama-Foundation/Metaworld/blob/b9839f6210b68c38feb2ad92df33f8fd7c38d689/metaworld/envs/sawyer_basketball_v3.py#L87) asks for something else, and [says so in a comment](https://github.com/Farama-Foundation/Metaworld/blob/b9839f6210b68c38feb2ad92df33f8fd7c38d689/metaworld/envs/sawyer_basketball_v3.py#L147-L156): "Force target to be slightly above basketball hoop".

The ball's centre has to enter a region above the hoop whose lowest point is 260 mm above the table. The [rim's centreline](https://github.com/Farama-Foundation/Metaworld/blob/b9839f6210b68c38feb2ad92df33f8fd7c38d689/metaworld/assets/objects/assets/basketballhoop.xml#L11-L23) sits at 249 mm. Even a perfectly centred drop leaves the region 11 mm before the ball's centre reaches the rim.

![Two diagrams. Left, side view: the credited zone for the ball's centre is a violet ellipse above the hoop whose lowest point is 260 mm, above the rim at 249 mm; a ball drawn at the typical published hold sits inside it, against the backboard. Right, top view: where 400 published-policy episodes left the ball at their scored step. Most points form a line along the backboard, over the rim tube: 291 sit against the backboard, 3 are held above the opening, and none passed through it.](media/02-where.png)

That much isn't news. In 2020, while weighing whether to end episodes at success, a Meta-World developer [noted](https://github.com/Farama-Foundation/Metaworld/pull/248#discussion_r515678920) that "success would be true before the robot has a chance to drop the ball into the hoop", and that if the simulation ran on, "the other components of the reward would tell the robot to go pick it up again". Papers describe the goal both ways. [TemporalOT](https://proceedings.neurips.cc/paper_files/paper/2024/file/dcd297696d0bb304ba426b3c5a679c37-Paper-Conference.pdf#page=7) says the ball goes "to a target position above the rim"; [GeoManip](https://arxiv.org/pdf/2501.09783#page=30) and [ORCA](https://arxiv.org/pdf/2502.05397#page=18) say it goes through or into the hoop.

We found no paper that checks whether the ball goes through the hoop.

## What the robots do

![Bar chart, share of episodes credited and share with the ball through the hoop. Meta-World's own expert: 99% credited, 0% through. TD-MPC2's released checkpoints: 100% and 0%. Sample Factory: 100% and 0%. Our networks that copy the expert: 95% and 0%. Our control networks trained on edited demonstrations: 95% and 95%.](media/03-scoreboard.png)

*The last two rows are our own controlled test, described below.*

**The benchmark's own expert.** Meta-World ships a scripted policy for every task. On Basketball it is credited (its success flag turns on) on 99 of 100 layouts, random starting positions for the ball and hoop, and puts the ball through the hoop on none. It parks the ball in the zone and holds it, typically for about 400 steps.

Many imitation papers train on this expert. [3D Diffusion Policy](https://www.roboticsproceedings.org/rss20/p067.pdf#page=16) (DP3) trains on its demonstrations and reports 98% on Basketball; six papers that reuse its protocol, among them [H3DP](https://arxiv.org/pdf/2505.07819v2#page=22) and [ManiFlow](https://arxiv.org/pdf/2509.01819v1#page=20), report 96–100%. We didn't run their checkpoints. Our test below shows that small networks that copy this expert copy its ending too; we haven't run a DP3 policy.

**Robots that learned from reward.** We ran [TD-MPC2](https://huggingface.co/nicklashansen/tdmpc2/tree/8fb2a82efb3bae96941da440128fe1332e4394fd/metaworld)'s three released Basketball checkpoints (model-based reinforcement learning) and a released [Sample Factory agent](https://huggingface.co/qgallouedec/basketball-v2/tree/294a607d64edab2c2b55096e1b7b3dd9a9723646) (model-free) on 100 layouts each, following their authors' evaluation code but with deterministic actions (each policy's most likely action, no random sampling). They come from the version of the task before a [2024 fix](https://github.com/Farama-Foundation/Metaworld/pull/476), first released in 2025: a scene-file bug kept the ball's start fixed, so only the hoop moved. We ran them on a rebuild of that version, as they were trained; our controlled test uses the current one. Almost every time, each grasped the ball, carried it over and held it until the clock ran out.

And almost none hold it over the opening. Most hold it against the backboard: the median ball sits 44 mm from the hoop's axis, right over the rim tube, and 42 mm above the rim. To drop through, its centre would have to pass within 34 mm of the axis.

The task's training reward pays 10 points for every step the ball spends in the zone, and about 0.01 a step after it falls through.

## Would the score notice a dunk?

We recorded 50 expert demonstrations and made an edited copy of each: identical up to the first credit, after which the robot centres the ball over the hoop for 60 steps and opens the gripper. Because the expert is usually credited early, the edit changed 81.5% of the training actions. We trained five small networks to imitate each version: A on the original, B on the edit. We tested all ten on the same 100 new layouts and ran every attempt for the full 500 steps.

![Side-by-side re-render of our two controllers on the same start, at half speed. Left, A: copies the expert. Right, B: edited ending. Both are credited at step 93. A keeps holding the ball above the rim; B centres it and lets go, and the ball drops through the hoop at step 169, after which B's success flag is off.](media/04-pair.mp4)

*Our two controllers on the same start, re-rendered from the simulator's recorded states. Half speed, no cuts; one simulation step is 12.5 ms.*

The two sets of demonstrations are identical until the first credit, so we expected equal success rates. We got them: 475 and 476 of 500. Between networks trained with the same seed, the difference was −3 to +2 successes per 100 attempts. Balls through the hoop went from **0 to 475**. Of those 475, 344 dropped cleanly, 23 more fell through without touching the rim, and 108 grazed the simulated rim by up to 4 mm, 83 of them from one B network.

- **In 62 of B's 476 credited attempts, the first credit came from the released ball falling through the zone.** The score credits a centred drop too.
- **The reward isn't indifferent.** In all 469 pairs (same layout, matched networks) where both were credited, A, which never let go, earned more over 500 steps.

We also retrained without the time-step input, in case B had simply learned when to open. A still made no baskets. B made 437 in 500.

The incentive shows up in training data too. A [public archive](https://huggingface.co/datasets/ml-jku/meta-world/blob/80192a4d60787a394bfc8cec7a1745de91cfc9cc/2M/basketball-v2.npz) holds all 10,000 training episodes of an [agent that learned from reward](https://arxiv.org/pdf/2306.14884v2#page=5). Of the 4,089 that got the ball into the zone, 42 ever put it through the hoop. Their median return was 988, and the best 1,403, below the 1,503 needed for the top thousand. Pick demonstrations by return and you pick holders.

![Histogram of episode returns for the 4,089 archive episodes that reached the scoring zone. The 42 episodes that put the ball through the hoop are marked in lime below the axis; all sit below the top-1,000 cutoff at a return of 1,503.](media/05-archive.png)

## Two scoring rules. Neither checks for a dunk.

Papers score Meta-World in two ways:
- **Any step** (also called success once): the episode counts if the success flag is ever on. Meta-World's [evaluation helper](https://github.com/Farama-Foundation/Metaworld/blob/b9839f6210b68c38feb2ad92df33f8fd7c38d689/metaworld/evaluation.py#L48-L82), DP3 and most codebases we surveyed do this. The helper also stops the episode there, so what happens next is never recorded.
- **Final step:** the flag must be on at the last step. [TD-MPC2](https://arxiv.org/pdf/2310.16828v2#page=20) and [TemporalOT](https://proceedings.neurips.cc/paper_files/paper/2024/file/dcd297696d0bb304ba426b3c5a679c37-Paper-Conference.pdf#page=6) score this way.

![Controllers A and B on the same start. Top: credit tracks. A is credited from step 93 to the end; B is credited at step 93, briefly again as the falling ball crosses the zone, then not at all after it dunks at step 169. Middle: cumulative reward, 4,272 for A and 766 for B. Bottom: the any-step rule credits both; the final-step rule credits A and fails B.](media/06-rules-reward.png)

Under the first rule, a dunk changes nothing. Under the second, it's a failure. Published Basketball numbers mix the two, so TD-MPC2's 100% and DP3's 98% aren't the same measurement. Neither counts what the task asks for.

When a published policy did put the ball through, it was by accident. With its default sampled actions, the Sample Factory agent was credited in 90 of 100 episodes and loosened its grip in three; the ball rolled off the rim and fell through. TD-MPC2 did the same once in 90 sampled episodes. All of these counted as successes at some step and as failures at the last.

## Two ways a score can miss the task

We looked for the same kind of gap in seven other widely used benchmarks: we ran each check in simulation, tried to rule out intended design, and searched issue trackers and papers for earlier reports. [SimAudit](https://arxiv.org/abs/2611.25179v1) has documented the general patterns, credit while the object is still held and early stopping that hides what follows, in RoboTwin 2.0, RoboCasa365 and RoboDojo, and several checks we recommend below follow it. [Chen et al.](https://arxiv.org/abs/2609.37771) found similar bugs in RoboTwin and VLABench, such as a juice carton dropped during extraction that still counts as fetched. Apart from LIBERO, the benchmarks below are ones neither covered. Most of what we found is one of two kinds: credit for a state the robot passes on the way (Basketball's kind), or credit for something other than what the task describes.

### Scored before it's done

**Credited on the way past.** ManiSkill 3 records two numbers: success once and success at end. Its [guide](https://github.com/haosulab/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/docs/source/user_guide/learning_from_demos/setup.md?plain=1#L105) for learning from demonstrations calls success once the metric "typically reported in research", and by default its environments [end episodes at the first success](https://github.com/haosulab/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/envs/sapien_env.py#L1062-L1071). Its published reinforcement-learning (PPO) checkpoints, which generated its official RL demonstrations, come from a training script that ends episodes that way by default, and a maintainer has [noted](https://github.com/haosulab/ManiSkill/issues/874) that such policies learn to maximize success once. We ran them to the end:
- **Push Cube and Pull Cube:** 50 of 50 credited at some step, **0 of 50** at the end.
- **Roll Ball:** 75 of 100 at some step, 0 at the end. All 830 official demonstrations end while the ball is still rolling across the goal; keep simulating and 828 of them roll off the table.
- **Pick Cube:** 49 of 50 at both. A policy can hold a success when the task asks it to.

We used CPU physics; the checkpoints were trained on GPU physics, so exact rates may differ. ManiSkill's own baselines already log success at end. We'd like papers to report it too.

![Roll Ball, three frames from one rollout of ManiSkill's published PPO policy: credited at step 46, past the goal at step 52, off the table at step 80. Below, a dumbbell chart for ten published checkpoints, comparing the share credited at some step with the share credited at the end. Push Cube, Pull Cube and Roll Ball fall to 0% at the end; Pick Cube stays at 98%.](media/07-maniskill.png)

**The robot never has to let go.** [SimplerEnv](https://github.com/simpler-env/SimplerEnv/tree/eddb5690749a1e34267807c0f7b5eede323918d7)'s Bridge tasks are widely used to evaluate vision-language-action (VLA) models such as Octo, OpenVLA and π0. Its [success code](https://github.com/simpler-env/ManiSkill2_real2sim/blob/ef7a4d4fdf4b69f2c2154db5b15b9ac8dfe10682/mani_skill2_real2sim/envs/custom_scenes/put_on_in_scene.py#L75-L121) asks whether the object is over the target at the last step. Nothing asks whether the gripper let go, and the contact check, used only for the carrot and block tasks, skips every robot link. A scripted robot that carries the object over the target and holds it there was credited in 93 of 96 episodes with the object still in its gripper, a median 1.4 cm above the target. Users reported this in issues [#113](https://github.com/simpler-env/SimplerEnv/issues/113) and [#129](https://github.com/simpler-env/SimplerEnv/issues/129). In #113 a SimplerEnv collaborator replied that the check never looks at whether the gripper opened; in #129 the reply suggested turning on the contact check. What's new is the rate, and why that check doesn't help: counting robot links rejected all 16 held end states we tried, 8 hovering and 8 pressed onto the target. We did not run published VLA policies, so we can't say how often their successes are held objects.

![SimplerEnv's success code, with the contact filter that ignores the robot's links and the success line with no release term underlined. Below, bars: a scripted robot that never lets go is credited in 24 of 24 carrot-on-plate, 21 of 24 spoon-on-towel, 24 of 24 eggplant-in-basket and 24 of 24 block-on-block episodes.](media/08-simpler.png)

**A wrench that counts as hung at 5%.** ToolHang, robomimic's hardest task (Diffusion Policy reports it too), credits the wrench as hung once its hole is [5% of the way onto the hook](https://github.com/ARISE-Initiative/robosuite/blob/c848ca848020d0c4ccdd10c5056bd06f2a195ba2/robosuite/environments/manipulation/tool_hang.py#L720-L726), usually while the wrench is still dropping. robomimic ends evaluation at that instant; Diffusion Policy keeps each episode's best step. In 21 of the 200 human demonstrations, the credit lapses for more than a quarter second; with the robot made non-colliding, 15 lose it within 2 s. robomimic's released imitation policy (BC-RNN), run on newer physics than it was trained on, is credited in 9 of 50 episodes at some step and in 7 at the last. In Square, a sibling task, the "let go" test treats a gripper [more than 4.24 cm from the nut's centre](https://github.com/ARISE-Initiative/robosuite/blob/c848ca848020d0c4ccdd10c5056bd06f2a195ba2/robosuite/environments/manipulation/nut_assembly.py#L636-L640) as released, but [the handle sits 5.4 cm out](https://github.com/ARISE-Initiative/robosuite/blob/c848ca848020d0c4ccdd10c5056bd06f2a195ba2/robosuite/models/assets/objects/square-nut.xml#L13-L14), so a robot still gripping it passes (44 of 50 cases we constructed). Neither the human demonstrations nor the released policy we ran does this; [a similar report](https://github.com/ARISE-Initiative/robosuite/issues/830) covers robosuite's Pick Place.

### Scored for the wrong thing

**Success that exists only because joints are soft.**
- **Lever Pull.** The lever's joint is declared to swing from 0 to 90° downward, and the task description still says to pull it down. In 2020 the target was flipped to point up, because a downward one was "only solvable if the lever somehow phases through the table" ([PR #117](https://github.com/Farama-Foundation/Metaworld/pull/117)). The joint range wasn't updated. The expert now reaches the target by forcing the joint 84° past its limit, which MuJoCo's soft limits allow.
- **Button Press.** All four variants put the threshold 3 to 13 mm past the button's end stop, including Button Press Topdown, one of the ten tasks in Meta-World's standard MT10 set. The renders suggest the threshold is right (the button flush with its housing) and the joint range too short. The expert pushes 24 to 32 mm through the stop.
- **The test.** Stiffen just that one joint limit and the expert's success falls from 97–100% to **zero** on all five tasks. A control task, Drawer Open, stays at 100%.

![Two renders: a lever posed by us at its declared stop gets no credit; the expert's lever, forced 84° past that stop, is credited. A translucent violet wedge marks the angles the check credits. Below, a dumbbell chart of expert success as shipped and with one joint limit stiffened: Lever Pull and four Button Press tasks fall from 97–100% to 0%; the Drawer Open control stays at 100%.](media/09-limits.png)

**Same pose, opposite verdicts.** Gymnasium-Robotics' Shadow Hand tasks, a goal-conditioned RL benchmark since 2018, measure rotation error as 2·arccos(w) on the [quaternion difference](https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/600a0b425b5a8df64927c88feb9f8b36d9bfeeb6/gymnasium_robotics/envs/shadow_dexterous_hand/manipulate.py#L111-L113). A quaternion is four numbers that encode a rotation, and q and −q encode the same one; the formula gives a small angle for one and nearly 360° for the other. So whether a correct pose counts depends on which way the object turned to reach it. Turning a block the short way onto its goal is scored a failure in 17–44% of Block and Egg episodes. For 8% of Pen goals, the pen fails even when placed exactly on the goal pose, which caps Pen Rotate near 92%. [Issue #359](https://github.com/Farama-Foundation/Gymnasium-Robotics/issues/359) and [PR #360](https://github.com/Farama-Foundation/Gymnasium-Robotics/pull/360), which proposes a one-line fix, use a 180° example and give no rates; these show how often it bites. We did not test trained policies.

![The same block in the same final orientation, rendered twice: turned +90° it is scored a failure, turned −270° it is scored a success. Below, bars: the short turn onto the goal is scored a failure in 44% of Block Parallel episodes, 25% of Block Z, 18% of Block XYZ and Egg Rotate, and 17% of Block Full and Egg Full; for 8% of Pen goals even an exact placement fails.](media/10-hand.png)

**"Slide open the cabinet" counts at 7 cm.** FrankaKitchen, part of the D4RL offline-RL suite, credits each subtask when its joints are within 0.3 of their goal, in the joints' own units. On the sliding door, measured in metres, that tolerance means 30 cm. The tolerance comes from the [paper that introduced the tasks](https://arxiv.org/abs/1910.11956), which calls this one "slide open the cabinet". The door counts as open from 7 cm of its 44 cm travel. We stopped 43 human demonstrations at their first credit: the door was a median 8.4 cm open, all 43 counted, and they kept the credit even after 22 of the doors drifted back below 7 cm, because the default evaluation never re-checks a completed subtask. The human demonstrations themselves go on to open the door at least three-quarters of the way to its goal, in all 404 dataset episodes that earn this credit. The slack is in what a policy can get credit for; we didn't check whether published kitchen policies stop short.

![For each FrankaKitchen subtask, the span of its joint's travel that is credited, with the stated goal marked. Slide cabinet: credited from 7 to 44 cm. Microwave: 26–60°. Hinge cabinet: 66–90°. Light switch: 56–100%. Bottom knob: 33–67°. Top knob: 36–70°.](media/11-kitchen.png)

**A cabinet that never moves.** In Meta-World's Plate Slide Side, the cabinet is meant to move with the goal every episode, as it does in Plate Slide. One line of reset code [writes to a value MuJoCo recomputes on the next step](https://github.com/Farama-Foundation/Metaworld/blob/b9839f6210b68c38feb2ad92df33f8fd7c38d689/metaworld/envs/sawyer_plate_slide_side_v3.py#L114), so it never moves. Every "random" layout is the same physical scene; only the scored target, a small marker, moves, up to 73 mm from the cabinet's centre. With the plate's start also fixed, one recorded motion passes all 100 layouts. The line arrived with the July 2023 port to the new MuJoCo bindings ([PR #421](https://github.com/Farama-Foundation/Metaworld/pull/421)), so results on the older mujoco-py versions are unaffected. We found no earlier report.

![Overhead render of the Plate Slide Side scene with 50 violet markers drawn on top, showing the scored targets clustered inside a cabinet that sits in the same place in all 50 layouts. A strip chart beside it: the cabinet-to-target gap is always 0 mm in Plate Slide and 15–73 mm in Plate Slide Side.](media/12-plate.png)

### What held up, and where we were wrong

**ACT: early, but mostly not wrong.** In ACT's simulated [Transfer Cube](https://github.com/tonyzhaozh/act/blob/742c753c0d4a5d87076c8f69e5628c79a8cc5488/sim_env.py#L143-L167) task, full credit comes once one particular finger of the receiving gripper touches the cube while it is off the table, a gap [reported in 2024](https://github.com/huggingface/gym-aloha/issues/4). Insertion gives it once the peg touches a pin inside the socket. We ran LeRobot's published ACT policies to the end of ACT's episodes: 400 steps for the cube, 500 for insertion. In 123 of 126 credited handoffs, the receiving arm ended up holding the cube alone; the credit came a median 0.38 s before the giving arm let go. In 101 of 104 credited insertions, the peg stayed inserted, in mid-air, to the end, and that credit wasn't early: the peg was as deep as the socket allows, though often tilted. One gap is new. The check never asks that the socket be lifted: a scripted arm that pushed the peg into a socket lying on the table got full credit on 19 of 20 layouts, and the published policy did this once.

![Two segmented bars. Transfer Cube: in 123 of 126 credited handoffs the receiver ends up holding the cube alone; 3 dropped it after credit. Insertion: in 101 of 104 credited episodes the peg stays inserted, in mid-air, to the end. Note: only 72 of the 104 still show the reward at the last step, because pin contact flickers.](media/13-act.png)

The obvious fix would have been worse. Once seated, the peg's contact with the pin flickers: 103 pegs were still inserted at the last step, but only 72 touched the pin. Over ACT's 500 steps, scoring the final step would have failed 31 real insertions (11 within LeRobot's 400), and requiring half a second of unbroken contact would have cut LeRobot's 400-step success rate from 18.4% to 10.0%.

**LIBERO.** Beyond predicate issues already reported ([#149](https://github.com/Lifelong-Robot-Learning/LIBERO/issues/149), [#157](https://github.com/Lifelong-Robot-Learning/LIBERO/issues/157)), its goal checks held up in everything we tried. In 6,500 episodes started from LIBERO's stored states, no task began already solved, and in LIBERO-Goal, whose ten tasks share one scene, no demonstration for one task satisfied another's goal (0 of 4,500 pairs). Its weak spot is the stored starting states, some with objects partly inside the table.

**The bowls.** In 99 of 100 LIBERO bowl-stacking demonstrations, the stack wasn't touching the tray when the task first counted as done, which looked like another held-object credit. Then, in a MuJoCo reconstruction of the scene, we removed the arm instantly at that moment and let physics run. In 96 of 100, the bowls settled onto the tray. The early credit was real, as one user's audit of LIBERO-Spatial rollouts in [#157](https://github.com/Lifelong-Robot-Learning/LIBERO/issues/157) had also found (at most 9 of 331 successes lost on release), though that audit still argues the checks should require contact and dwell.

## What we'd like to see beside a robot score

![A violet card titled "Four questions for any robot success rate." 01: Any step, or the final step? 02: Does evaluation stop at the first success? 03: What does the check measure, in code? 04: What does the robot do next?](media/14-questions.png)

- **Say which rule you scored with,** the horizon, and whether episodes stop at the first success.
- **Run past success.** Meta-World's helper, robomimic, LeRobot and ManiSkill's environments stop there by default (ManiSkill's own baselines switch it off).
- **Test the checker, not just the policy:** a do-nothing policy, a replayed recording, a robot that holds instead of releasing, one stiffer joint, the same pose reached two ways.
- **Fix with care.** A stricter rule can be wrong the other way, as the flickering peg shows. Prefer checks of the physical outcome, such as depth, support or release.

Controllers A and B both score 95%. One of them put 475 balls through the hoop. The score can't say which.

## How this was made

- **Tools.** AI coding agents, including Anthropic's Claude Code, wrote most of the analysis code, ran the simulations and drafted notes under our direction. Separate agents in the same workspace rechecked the results: internal replication, not external review.
- **Evidence.** Every number we measured comes from a script and a saved table in the archive. Published checkpoints ran past their first success, with deterministic actions except robomimic's BC-RNN, which uses its own seeded sampling. Basketball v2 was rebuilt on MuJoCo 3.3 and checked against the original's recordings. SimplerEnv ran on its Linux build with rendering stubbed out; physics and the success code were unmodified.
- **Constructed cases.** Controller B, the never-release SimplerEnv script, the gripped Square nuts, the on-table ACT insertion and the placed Shadow Hand poses are ours. The published-policy runs show what released models do; they are not a census. We looked hardest at Meta-World, where we started.
- **Media.** The two Basketball clips, the cover and the Lever Pull, Shadow Hand and Plate Slide Side stills are the simulators' recorded states re-rendered in Blender. Geometry and poses are the simulators'. Colours, lighting and camera are ours, the table is drawn as a tile at the table top's height, and the table's low walls and the robot's pedestal are left out. The violet zone, the lever's wedge, the target discs, chips, counters and timelines are overlays drawn from the success checks. The raw MuJoCo footage is in the archive. Animated charts end on the same frame as their still versions.
- **Our own fix wasn't ready.** A basket check we drafted counted a ball that the official expert carried down through the ring while still gripping it, on one of the controlled test's layouts. It needs a release condition before anyone adopts it.
- **Related work.** [PermVLA](https://arxiv.org/pdf/2610.04659#page=29) hypothesised that demonstration endings shape what imitation learns; our paired test checks that on Basketball. [Salehi et al.](https://arxiv.org/pdf/2109.06826v3#page=7) report quality-diversity policies on Basketball v2 that release the ball toward the hoop, so not every policy holds.
- **Reports.** [Authors: file outreach 01–06 and 10–14 a few days before posting, then write "We filed these on [date]; replies so far: …".]

*Data, code and every replay: [github.com/oniani1/robot-success-audit](https://github.com/oniani1/robot-success-audit).*
