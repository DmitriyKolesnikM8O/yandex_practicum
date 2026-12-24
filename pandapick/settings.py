"""Общие константы и сборка конфигурации PPO для задачи PandaPickCube."""

from __future__ import annotations

from mujoco_playground.config import manipulation_params

TASK_NAME = "PandaPickCube"

ACTOR_LAYERS = (512, 256, 128)
CRITIC_LAYERS = (512, 256, 128)
NONLINEARITY = "elu"
POLICY_INIT_STD = 1.0

MLP_CLASS = "rsl_rl.models.mlp_model.MLPModel"
GAUSS_CLASS = "rsl_rl.modules.distribution.GaussianDistribution"


def make_ppo_config(observation_size) -> dict:
    """Вернуть словарь настроек OnPolicyRunner на основе пресета playground.

    Если наблюдения приходят словарём, критик дополнительно получает
    привилегированное состояние; иначе актор и критик видят один и тот же
    вектор состояния.
    """
    config = manipulation_params.rsl_rl_config(TASK_NAME).to_dict()
    config.pop("policy", None)

    config["actor"] = {
        "class_name": MLP_CLASS,
        "hidden_dims": list(ACTOR_LAYERS),
        "activation": NONLINEARITY,
        "distribution_cfg": {
            "class_name": GAUSS_CLASS,
            "init_std": POLICY_INIT_STD,
        },
    }
    config["critic"] = {
        "class_name": MLP_CLASS,
        "hidden_dims": list(CRITIC_LAYERS),
        "activation": NONLINEARITY,
    }

    critic_group = "privileged_state" if isinstance(observation_size, dict) else "state"
    config["obs_groups"] = {"actor": ["state"], "critic": [critic_group]}
    return config
