"""Короткий smoke-тест: обёртка RSL-RL, две итерации PPO и сохранение чекпоинта."""

import os
import tempfile

import jax
import pytest
import torch
from mujoco_playground import registry, wrapper_torch
from mujoco_playground.config import manipulation_params
from rsl_rl.runners import OnPolicyRunner

from pandapick.runtime import jax_rank, prepare_env_config
from pandapick.settings import TASK_NAME, make_ppo_config

jax.config.update("jax_default_matmul_precision", "highest")


def test_playground_ppo_preset_available():
    preset = manipulation_params.rsl_rl_config(TASK_NAME)
    assert preset.algorithm.class_name == "PPO"
    assert "policy" in preset


@pytest.fixture(scope="module")
def wrapped_env():
    env_cfg = registry.get_default_config(TASK_NAME)
    prepare_env_config(env_cfg)
    raw = registry.load(TASK_NAME, config=env_cfg)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    wrapped = wrapper_torch.RSLRLBraxWrapper(
        raw,
        num_actors=64,
        seed=1,
        episode_length=env_cfg.episode_length,
        action_repeat=1,
        device_rank=jax_rank(device),
    )
    wrapped.device = torch.device(device)
    wrapped.cfg = {}
    return wrapped, raw, device


def test_wrapper_dimensions(wrapped_env):
    wrapped, raw, _ = wrapped_env
    assert wrapped.num_envs == 64
    assert wrapped.num_actions == raw.action_size


def test_two_iterations_create_checkpoint(wrapped_env):
    wrapped, raw, device = wrapped_env
    runner_cfg = make_ppo_config(raw.observation_size)
    runner_cfg["max_iterations"] = 2
    runner_cfg["save_interval"] = 1

    with tempfile.TemporaryDirectory() as tmp:
        runner = OnPolicyRunner(wrapped, runner_cfg, tmp, device=device)
        runner.learn(num_learning_iterations=2, init_at_random_ep_len=False)
        saved = [name for name in os.listdir(tmp)
                 if name.startswith("model_") and name.endswith(".pt")]
        assert saved, "после обучения должен остаться хотя бы один чекпоинт"
