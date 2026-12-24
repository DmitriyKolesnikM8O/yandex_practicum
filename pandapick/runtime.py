"""Подбор вычислительного устройства и параметров среды под него."""

from __future__ import annotations

import platform
from typing import Any, Optional


def prepare_env_config(env_cfg: Any) -> Any:
    """Включить JAX-реализацию MJX, если CUDA-устройства не найдены."""
    import jax

    has_cuda = True
    try:
        has_cuda = bool(jax.devices("cuda"))
    except RuntimeError:
        has_cuda = False

    if not has_cuda:
        with env_cfg.unlocked():
            env_cfg.impl = "jax"
    return env_cfg


def choose_torch_device(device: Optional[str] = None) -> str:
    """Выбрать устройство PyTorch: явное значение, CUDA, MPS (macOS) или CPU."""
    if device is not None:
        return device

    import torch

    if torch.cuda.is_available():
        return "cuda:0"
    if platform.system() == "Darwin":
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return "mps"
    return "cpu"


def jax_rank(device: str) -> Optional[int]:
    """Номер CUDA-устройства для обёртки RSL-RL (None для CPU/MPS)."""
    if "cuda" not in device:
        return None
    return int(device.rsplit(":", 1)[-1])


def choose_env_count(num_envs: Optional[int] = None) -> int:
    """Число параллельных сред: явное, 4096 на CUDA или 64 на остальных."""
    if num_envs is not None:
        return num_envs

    import torch

    return 4096 if torch.cuda.is_available() else 64
