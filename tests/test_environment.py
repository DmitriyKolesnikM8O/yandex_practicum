"""Базовые проверки среды PandaPickCube из MuJoCo Playground."""

import jax
import pytest
from mujoco_playground import registry

from pandapick.runtime import prepare_env_config
from pandapick.settings import TASK_NAME

jax.config.update("jax_default_matmul_precision", "highest")


@pytest.fixture(scope="module")
def playground_env():
    cfg = registry.get_default_config(TASK_NAME)
    prepare_env_config(cfg)
    return registry.load(TASK_NAME, config=cfg)


def test_scene_loaded(playground_env):
    assert playground_env.mj_model is not None
    assert playground_env.mjx_model is not None


def test_observation_and_action_shapes(playground_env):
    obs = playground_env.observation_size
    if isinstance(obs, dict):
        assert "state" in obs
        assert all(all(d > 0 for d in v) if isinstance(v, tuple) else v > 0
                   for v in obs.values())
    else:
        assert obs > 0
    assert playground_env.action_size == 8


def test_reset_returns_state(playground_env):
    state = jax.jit(playground_env.reset)(jax.random.PRNGKey(7))
    assert state.obs is not None
    assert state.reward is not None
    assert state.done is not None


def test_step_with_zero_action(playground_env):
    reset = jax.jit(playground_env.reset)
    step = jax.jit(playground_env.step)
    state = reset(jax.random.PRNGKey(7))
    nxt = step(state, jax.numpy.zeros(playground_env.action_size))
    assert nxt.obs is not None
    assert nxt.reward is not None
    assert nxt.done is not None
