# Design recorded before fitting the models

18 December 2026. Local analysis plan, without an external timestamp or formal preregistration. The earlier scripted results informed this choice of task, training seed and controls.

Question: Does a small learned controller trained on demonstrations inherit the gap between task success and passage through the hoop? Can changing just the suffix of paired training episodes change that?

- Three sets of 50 trajectories, 500 actions each. Public Minari Basketball expert v2. Meta-World 3.1.2 MT1 seed 42 bundled expert. Same v3 trajectories through first success then the existing center-and-open continuation. Use matched pre-action observations and clip targets to [-1,1]. Check the common prefix and document any failed demos.
- Use a feedforward network with two 128-unit ReLU hidden layers, fitted by mean squared error on sampled transitions. The inputs are hand relative to ball, ball relative to goal, gripper opening, hand height and elapsed time. No success signal, contact data or simulator state beyond the normal observation. Fit seeds 0–4 with matched initialization and batches. No test-based model selection.
- Evaluate all 15 controllers on all 100 MT1 starts from seeds 9017 and 9018 in 3.1.2. Test all 500 steps without success termination and log first success, end success, held-at-first, total reward, downward crossings, through and clean counts. Apply the existing substep passage definitions unchanged. Include failed runs and disclose any implementation repair.
- Primary comparison is v3 paired demonstration sets on binary any-step success and through rate. The Minari model is a version-transfer check. Report variation over training seeds, don't treat repeated starts as independent. Avoid interpreting training on actions as direct reinforcement learning.
