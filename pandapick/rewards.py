"""Изменения весов награды, закреплённые за именами экспериментов."""

from __future__ import annotations

from typing import Any, Optional

# В каждом опыте меняется ровно один вес относительно baseline (8.0 / 0.3).
REWARD_OVERRIDES: dict[str, dict[str, float]] = {
    "box_target_strong": {"box_target": 40.0},
    "qpos_strong": {"robot_target_qpos": 30.0},
    "box_target_weak": {"box_target": 4.0},
}


def apply_reward_overrides(env_cfg: Any, experiment: Optional[str]) -> dict[str, float]:
    """Применить переопределения весов для указанного опыта и вернуть их копию."""
    overrides = dict(REWARD_OVERRIDES.get(experiment or "", {}))
    scales = env_cfg.reward_config.scales
    for name, value in overrides.items():
        setattr(scales, name, value)
    return overrides
