"""Physics-only (no renderer) construction of the ManiSkill2_real2sim Bridge envs.

SAPIEN 2.2.2 cannot create a Vulkan device here (WSL2 + lavapipe -> ErrorExtensionNotPresent), and there is
no win_amd64 wheel. Rendering never feeds back into physics or into evaluate(), so we swap the renderer for a
stub at runtime (no file in the repos is modified) and use obs_mode="state_dict". Everything that decides
success -- PhysX scene, assets, controllers, reset/settle logic, evaluate(), TimeLimit -- is the pinned code.
"""
import types
from collections import OrderedDict

import gymnasium as gym
import sapien.core as sapien_core

import mani_skill2_real2sim.envs  # noqa: F401  (registers env ids)
import mani_skill2_real2sim.envs.sapien_env as _se
import mani_skill2_real2sim.envs.custom_scenes.move_near_in_scene as _mn
import mani_skill2_real2sim.envs.custom_scenes.put_on_in_scene as _po


class _StubRenderer:
    def set_log_level(self, *args, **kwargs):
        pass

    def create_material(self):
        return types.SimpleNamespace()


class _EngineNoRender:
    def __init__(self, *args, **kwargs):
        self._engine = sapien_core.Engine(*args, **kwargs)

    def set_renderer(self, renderer):
        pass

    def __getattr__(self, name):
        return getattr(self._engine, name)


class _SapienProxy:
    SapienRenderer = staticmethod(lambda **kwargs: _StubRenderer())
    Engine = _EngineNoRender

    def __getattr__(self, name):
        return getattr(sapien_core, name)


_PATCHED = False


def patch():
    global _PATCHED
    if _PATCHED:
        return
    _se.sapien = _SapienProxy()

    def _no_cameras(self):
        self._cameras = OrderedDict()
        self._render_cameras = OrderedDict()

    _se.BaseEnv._setup_cameras = _no_cameras
    for cls in (_se.BaseEnv, _mn.MoveNearInSceneEnv, _po.PutEggplantInBasketScene):
        cls._setup_lighting = lambda self: None
    _PATCHED = True


ENV_IDS = {
    "carrot": "PutCarrotOnPlateInScene-v0",
    "spoon": "PutSpoonOnTableClothInScene-v0",
    "eggplant": "PutEggplantInBasketScene-v0",
    "stack": "StackGreenCubeOnYellowCubeBakedTexInScene-v0",
}


def make(env_id, **kwargs):
    """Same kwargs as simpler_env.make (prepackaged visual-matching config) except obs_mode."""
    patch()
    kw = dict(obs_mode="state_dict", prepackaged_config=True, disable_bad_material=True)
    kw.update(kwargs)
    return gym.make(env_id, **kw)


def make_raw(env_id, **kwargs):
    """For simpler_env/evaluation/maniskill2_evaluator.py's build_maniskill2_env call: its kwargs, but no images."""
    patch()
    kw = dict(kwargs)
    kw["obs_mode"] = "state_dict"
    kw.setdefault("disable_bad_material", True)
    return gym.make(env_id, **kw)
