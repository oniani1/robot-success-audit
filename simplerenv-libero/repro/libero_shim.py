"""Import LIBERO (pinned 8f1084e) without torch and without writing ~/.libero.

LIBERO's benchmark module imports torch only to torch.load() the .pruned_init
files. Those are zip-format pickles that hold a plain numpy array, so a
restricted unpickler that admits only numpy reconstruction is enough and avoids
running arbitrary pickle code from a downloaded file.
"""
import io
import os
import pickle
import sys
import types
import zipfile

LIBERO_SRC = os.environ.get("LIBERO_SRC", r"<data>\downloads\vla-sims\src\LIBERO")
os.environ.setdefault("LIBERO_CONFIG_PATH", r"<data>\downloads\vla-sims\libero-config")
if LIBERO_SRC not in sys.path:
    sys.path.insert(0, LIBERO_SRC)

import numpy as np  # noqa: E402

_ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("_codecs", "encode"),
}


class _NumpyOnly(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def load_init_states(path):
    with zipfile.ZipFile(path) as z:
        name = [n for n in z.namelist() if n.endswith("data.pkl")][0]
        return _NumpyOnly(io.BytesIO(z.read(name)), encoding="latin1").load()


if "torch" not in sys.modules:
    _fake = types.ModuleType("torch")
    _fake.load = lambda p, *a, **k: load_init_states(p)
    sys.modules["torch"] = _fake

from libero.libero import benchmark, get_libero_path  # noqa: E402
from libero.libero.envs import OffScreenRenderEnv  # noqa: E402,F401
from libero.libero.envs.env_wrapper import ControlEnv  # noqa: E402

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"]


def suite_tasks(suite):
    b = benchmark.get_benchmark_dict()[suite]()
    out = []
    for i in range(b.n_tasks):
        t = b.get_task(i)
        out.append(dict(
            suite=suite, index=i, name=t.name, language=t.language,
            bddl=os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file),
            init=os.path.join(get_libero_path("init_states"), t.problem_folder, t.init_states_file),
        ))
    return out


def make_env(bddl, render=False, size=128, cams=("agentview", "robot0_eye_in_hand")):
    kw = dict(bddl_file_name=bddl)
    if render:
        kw.update(has_offscreen_renderer=True, use_camera_obs=True,
                  camera_heights=size, camera_widths=size, camera_names=list(cams))
    else:
        kw.update(has_offscreen_renderer=False, use_camera_obs=False)
    return ControlEnv(**kw)


DUMMY_OPENVLA = np.array([0, 0, 0, 0, 0, 0, -1.0])
ZERO = np.zeros(7)
