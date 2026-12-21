"""The batched planner must reproduce the release planner. Feeds recorded observations to both with
identical RNG states and compares the actions. Run with the tdmpc2 venv: python -I test_batched_plan.py"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import run_tdmpc2 as R  # noqa: E402
import batched_plan  # noqa: E402


def main():
    cfg = R.make_cfg()
    agent = R.TDMPC2(cfg)
    agent.load(torch.load(R.CKPTS / 'mw-basketball-2.pt', map_location='cpu', weights_only=True))
    rng = np.random.default_rng(0)
    obs = torch.from_numpy(rng.normal(0, 0.3, (12, 39)).astype(np.float32))
    worst = 0.0
    for eval_mode in (True, False):
        prev = None
        for k in range(len(obs)):
            for lib in (np.random, torch):
                lib.manual_seed(100 + k) if lib is torch else lib.seed(100 + k)
            a_ref = agent.act(obs[k], t0=k == 0, eval_mode=eval_mode)
            np.random.seed(100 + k)
            torch.manual_seed(100 + k)
            a_bat, prev = batched_plan.act(agent, obs[k:k + 1], k == 0, eval_mode, prev)
            assert torch.allclose(prev[0], agent._prev_mean, atol=1e-5), (k, eval_mode)
            worst = max(worst, float((a_ref - a_bat[0]).abs().max()))
    print('max |action difference| over 24 planning calls:', worst)
    # float32 reductions in a different order; the run that shipped with this report saw 1.3e-5 at most
    assert worst < 1e-4


if __name__ == '__main__':
    main()
