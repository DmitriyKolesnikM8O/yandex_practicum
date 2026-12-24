"""Запуск обучения политики PPO для PandaPickCube."""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime

from pandapick.rewards import apply_reward_overrides
from pandapick.runtime import (
    choose_env_count,
    choose_torch_device,
    jax_rank,
    prepare_env_config,
)
from pandapick.settings import TASK_NAME, make_ppo_config

import jax
import torch
from mujoco_playground import registry, wrapper_torch
from rsl_rl.runners import OnPolicyRunner

jax.config.update("jax_default_matmul_precision", "highest")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Обучение PandaPickCube (PPO, RSL-RL)")
    parser.add_argument("--exp_name", default=None,
                        help="Название опыта; по умолчанию PandaPickCube_<дата_время>")
    parser.add_argument("--num_envs", type=int, default=None,
                        help="Число параллельных сред (4096 на CUDA, иначе 64)")
    parser.add_argument("--max_iters", type=int, default=1001,
                        help="Число итераций обучения (по умолчанию 1001)")
    parser.add_argument("--device", default=None,
                        help="Устройство PyTorch: cuda:0, mps или cpu")
    parser.add_argument("--resume", default=None,
                        help="Чекпоинт, с которого продолжить обучение")
    parser.add_argument("--save_interval", type=int, default=50,
                        help="Шаг сохранения чекпоинтов (по умолчанию 50)")
    parser.add_argument("--seed", type=int, default=1,
                        help="Случайный seed обучения (по умолчанию 1)")
    return parser


def pick_log_dir(exp_name: str | None, resume: str | None) -> str:
    if exp_name:
        folder = exp_name
    elif resume:
        folder = os.path.basename(os.path.dirname(os.path.abspath(resume)))
    else:
        folder = f"{TASK_NAME}_{datetime.now():%Y%m%d_%H%M%S}"
    path = os.path.join("logs", folder)
    os.makedirs(path, exist_ok=True)
    return path


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    device = choose_torch_device(args.device)
    num_envs = choose_env_count(args.num_envs)
    device_rank = jax_rank(device)
    log_dir = pick_log_dir(args.exp_name, args.resume)

    print(f"Задача:             {TASK_NAME}")
    print(f"Устройство:         {device}")
    print(f"Сред в параллель:   {num_envs}")
    print(f"Итераций:           {args.max_iters}")
    print(f"Каталог результатов: {log_dir}\n")

    env_cfg = registry.get_default_config(TASK_NAME)
    prepare_env_config(env_cfg)
    overrides = apply_reward_overrides(env_cfg, args.exp_name)

    with open(os.path.join(log_dir, "reward_scales.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(env_cfg.reward_config.scales), fh, indent=2)

    raw_env = registry.load(TASK_NAME, config=env_cfg)

    wrapped = wrapper_torch.RSLRLBraxWrapper(
        raw_env,
        num_actors=num_envs,
        seed=args.seed,
        episode_length=env_cfg.episode_length,
        action_repeat=1,
        device_rank=device_rank,
    )
    wrapped.device = torch.device(device)
    wrapped.cfg = {}

    runner_cfg = make_ppo_config(raw_env.observation_size)
    runner_cfg["seed"] = args.seed
    runner_cfg["max_iterations"] = args.max_iters
    runner_cfg["save_interval"] = args.save_interval

    cfg_path = os.path.join(log_dir, "config.json")
    with open(cfg_path, "w", encoding="utf-8") as fh:
        json.dump(runner_cfg, fh, indent=2, default=str)
    if overrides:
        print(f"Переопределение весов награды: {overrides}")
    print(f"Конфигурация PPO: {cfg_path}\n")

    runner = OnPolicyRunner(wrapped, runner_cfg, log_dir, device=device)
    if args.resume:
        print(f"Продолжение с чекпоинта: {args.resume}")
        runner.load(args.resume, map_location=device)

    print("Старт обучения.")
    started = time.time()
    runner.learn(num_learning_iterations=args.max_iters, init_at_random_ep_len=False)
    spent = time.time() - started

    print(f"\nОбучение закончено: {spent:.0f} с (~{spent / 60:.1f} мин).")
    print(f"Чекпоинты и события TensorBoard: {log_dir}")


if __name__ == "__main__":
    main()
