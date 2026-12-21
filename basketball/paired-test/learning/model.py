from pathlib import Path
import sys
import numpy as np

DATA = Path(__file__).resolve().parent
NO_CLOCK = '--no-clock' in sys.argv
ROOT = DATA/'no-clock' if NO_CLOCK else DATA
SOURCES = ('script', 'center') if NO_CLOCK else ('script', 'center', 'minari')


def features(o, t):
    if NO_CLOCK:
        t = np.zeros_like(t)
    hand, ball = o[..., :3], o[..., 4:7]
    return np.concatenate(((hand-ball)*10, (ball-o[..., -3:])*5, o[..., 3:4],
                           hand[..., 2:3]*5, np.asarray(t)[..., None]/100), axis=-1).astype(np.float32)


def load_policy(label, seed):
    with np.load(ROOT/f'{label}-{seed}.npz') as weights:
        w, b, u, c, v, d = [weights[key] for key in weights.files]

    def predict(o, t):
        x = np.maximum(w @ features(o,t) + b, 0)
        return np.clip(v @ np.maximum(u @ x + c, 0) + d, -1, 1)

    return predict
