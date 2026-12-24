"""Оценка обученной политики PandaPickCube: прогон эпизодов и запись видео."""

from __future__ import annotations

import argparse
import os
import time

from pandapick.runtime import choose_torch_device, jax_rank, prepare_env_config
from pandapick.settings import TASK_NAME, make_ppo_config

import jax
import mujoco
import mujoco.viewer
import numpy as np
import torch
from mujoco_playground import registry, wrapper_torch
from rsl_rl.runners import OnPolicyRunner

jax.config.update("jax_default_matmul_precision", "highest")

# Куда поднялся куб, чтобы эпизод считался захватом (метры над сценой).
LIFT_THRESHOLD = 0.2
# Насколько близко куб должен оказаться к цели в конце эпизода.
GOAL_DISTANCE = 0.05

# Индексы свободного сустава куба в qpos: x, y, z.
CUBE_X, CUBE_Y, CUBE_Z = 9, 10, 11
RENDER_EVERY = 2
FRAME_WIDTH, FRAME_HEIGHT = 640, 480


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Проверка политики PandaPickCube")
    parser.add_argument("--checkpoint", required=True,
                        help="Путь к файлу model_N.pt")
    parser.add_argument("--device", default=None,
                        help="Устройство PyTorch (автовыбор cuda/mps/cpu, если не задано)")
    parser.add_argument("--record", default=None,
                        help="Куда записать mp4; без флага открывается интерактивный просмотр")
    parser.add_argument("--episodes", type=int, default=5,
                        help="Число эпизодов (по умолчанию 5)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Базовый seed; эпизод i получает seed + i (по умолчанию 42)")
    parser.add_argument("--cube_x", type=float, default=None,
                        help="Фиксированная начальная координата куба X")
    parser.add_argument("--cube_y", type=float, default=None,
                        help="Фиксированная начальная координата куба Y")
    parser.add_argument("--obs_noise", type=float, default=0.0,
                        help="Сигма гауссовского шума наблюдений (по умолчанию 0)")
    return parser


def load_policy(checkpoint: str, device: str):
    """Собрать среду с одним актором, загрузить чекпоинт и вернуть политику."""
    env_cfg = registry.get_default_config(TASK_NAME)
    prepare_env_config(env_cfg)
    env = registry.load(TASK_NAME, config=env_cfg)

    wrapped = wrapper_torch.RSLRLBraxWrapper(
        env,
        num_actors=1,
        seed=1,
        episode_length=env_cfg.episode_length,
        action_repeat=1,
        device_rank=jax_rank(device),
    )
    wrapped.device = torch.device(device)
    wrapped.cfg = {}

    runner_cfg = make_ppo_config(env.observation_size)
    folder = os.path.dirname(os.path.abspath(checkpoint))
    runner = OnPolicyRunner(wrapped, runner_cfg, folder, device=device)
    runner.load(checkpoint, map_location=device)
    return runner.get_inference_policy(device=device), env, env_cfg


def cube_height(state) -> float:
    return float(state.data.qpos[..., CUBE_Z])


def cube_position(state) -> np.ndarray:
    qpos = state.data.qpos
    return np.array([float(qpos[..., CUBE_X]),
                     float(qpos[..., CUBE_Y]),
                     float(qpos[..., CUBE_Z])])


def goal_position(state) -> np.ndarray:
    return np.array(state.info["target_pos"]).flatten()


def goal_distance(state) -> float:
    return float(np.linalg.norm(goal_position(state) - cube_position(state)))


def move_cube(state, x: float | None, y: float | None):
    if x is None and y is None:
        return state
    qpos = state.data.qpos
    if x is not None:
        qpos = qpos.at[..., CUBE_X].set(x)
    if y is not None:
        qpos = qpos.at[..., CUBE_Y].set(y)
    return state.replace(data=state.data.replace(qpos=qpos))


def to_policy_input(obs, noise: float) -> torch.Tensor:
    tensor = wrapper_torch._jax_to_torch(obs)
    if noise > 0.0:
        tensor = tensor + torch.randn_like(tensor) * noise
    return tensor


def select_action(policy, obs_tensor: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        action = policy({"state": obs_tensor})
        return torch.clip(action, -1.0, 1.0)


def state_obs(state, is_dict_obs: bool):
    return state.obs["state"] if is_dict_obs else state.obs


def status_text(flag: bool) -> str:
    return "да" if flag else "нет"


def episode_summary(index: int, total: int, reward: float,
                    lifted: bool, delivered: bool, error: float) -> str:
    return (f"Эпизод {index + 1}/{total}: награда {reward:.2f}, "
            f"захват: {status_text(lifted)}, доставка: {status_text(delivered)}, "
            f"ошибка у цели: {error:.3f} м (порог {GOAL_DISTANCE:.2f} м)")


def final_summary(rewards: list[float], lifts: int, deliveries: int) -> str:
    count = len(rewards)
    mean_reward = sum(rewards) / count if count else 0.0
    return (f"Итог: захваты={lifts}/{count}, доставка={deliveries}/{count}, "
            f"средняя награда={mean_reward:.2f}")


def run_episode(env, policy, seed: int, episode_length: int, is_dict_obs: bool,
                reset_fn, step_fn, cube_x=None, cube_y=None, obs_noise=0.0):
    """Прокрутить один эпизод и вернуть траекторию и показатели."""
    state = move_cube(reset_fn(jax.random.PRNGKey(seed)), cube_x, cube_y)

    trajectory = [state]
    reward_sum = 0.0
    highest = cube_height(state)
    error = goal_distance(state)

    for _ in range(episode_length):
        obs_t = to_policy_input(state_obs(state, is_dict_obs), obs_noise)
        action = select_action(policy, obs_t)
        state = step_fn(state, wrapper_torch._torch_to_jax(action.flatten()))
        trajectory.append(state)

        reward_sum += float(state.reward)
        highest = max(highest, cube_height(state))
        error = goal_distance(state)
        if bool(state.done):
            break

    return {
        "trajectory": trajectory,
        "reward": reward_sum,
        "lifted": highest > LIFT_THRESHOLD,
        "delivered": error < GOAL_DISTANCE,
        "error": error,
    }


def show_interactive(env, policy, args, env_cfg, is_dict_obs: bool) -> None:
    print("Интерактивный просмотр через mujoco.viewer.")
    print("Если контейнер запущен с noVNC: http://localhost:6080/vnc.html\n")

    reset_fn = jax.jit(env.reset)
    step_fn = jax.jit(env.step)

    model = env.mj_model
    sim_data = mujoco.MjData(model)
    rewards: list[float] = []
    lifts = deliveries = 0

    with mujoco.viewer.launch_passive(model, sim_data) as viewer:
        for index in range(args.episodes):
            state = move_cube(reset_fn(jax.random.PRNGKey(args.seed + index)),
                              args.cube_x, args.cube_y)
            episode_reward = 0.0
            highest = cube_height(state)
            error = goal_distance(state)

            for _ in range(env_cfg.episode_length):
                if not viewer.is_running():
                    print("Окно просмотра закрыто.")
                    return

                obs_t = to_policy_input(state_obs(state, is_dict_obs), args.obs_noise)
                action = select_action(policy, obs_t)
                state = step_fn(state, wrapper_torch._torch_to_jax(action.flatten()))

                episode_reward += float(state.reward)
                highest = max(highest, cube_height(state))
                error = goal_distance(state)

                sim_data.qpos[:] = np.array(state.data.qpos).flatten()
                sim_data.qvel[:] = np.array(state.data.qvel).flatten()
                mujoco.mj_forward(model, sim_data)
                viewer.sync()
                time.sleep(env.dt)

                if bool(state.done):
                    break

            lifted = highest > LIFT_THRESHOLD
            delivered = error < GOAL_DISTANCE
            lifts += int(lifted)
            deliveries += int(delivered)
            rewards.append(episode_reward)
            print(episode_summary(index, args.episodes, episode_reward,
                                  lifted, delivered, error))

    if rewards:
        print("\n" + final_summary(rewards, lifts, deliveries))


def save_video(env, policy, args, env_cfg, is_dict_obs: bool, path: str) -> None:
    import imageio.v3 as iio

    reset_fn = jax.jit(env.reset)
    step_fn = jax.jit(env.step)

    fps = 1.0 / env.dt / RENDER_EVERY
    frames: list = []
    rewards: list[float] = []
    lifts = deliveries = 0

    for index in range(args.episodes):
        result = run_episode(
            env, policy,
            seed=args.seed + index,
            episode_length=env_cfg.episode_length,
            is_dict_obs=is_dict_obs,
            reset_fn=reset_fn,
            step_fn=step_fn,
            cube_x=args.cube_x,
            cube_y=args.cube_y,
            obs_noise=args.obs_noise,
        )
        lifted, delivered = result["lifted"], result["delivered"]
        lifts += int(lifted)
        deliveries += int(delivered)
        rewards.append(result["reward"])
        print(episode_summary(index, args.episodes, result["reward"],
                              lifted, delivered, result["error"]))

        sampled = result["trajectory"][::RENDER_EVERY]
        frames.extend(env.render(sampled, height=FRAME_HEIGHT, width=FRAME_WIDTH))

    print("\n" + final_summary(rewards, lifts, deliveries))
    print(f"Видео: {path} ({len(frames)} кадров, {fps:.0f} fps)")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    iio.imwrite(path, np.stack(frames), fps=fps)
    print("Запись завершена.")


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    torch.manual_seed(args.seed)
    device = choose_torch_device(args.device)

    print(f"Чекпоинт: {args.checkpoint} ({device})")
    policy, env, env_cfg = load_policy(args.checkpoint, device)
    is_dict_obs = isinstance(env.observation_size, dict)
    print(f"Среда: {TASK_NAME}; эпизодов: {args.episodes}\n")

    if args.record is not None:
        save_video(env, policy, args, env_cfg, is_dict_obs, args.record)
    else:
        show_interactive(env, policy, args, env_cfg, is_dict_obs)


if __name__ == "__main__":
    main()
