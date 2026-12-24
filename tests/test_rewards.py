"""Проверка таблицы переопределений награды (без тяжёлых зависимостей)."""

from types import SimpleNamespace

from pandapick.rewards import REWARD_OVERRIDES, apply_reward_overrides


def make_cfg():
    scales = SimpleNamespace(
        box_target=8.0,
        gripper_box=4.0,
        no_floor_collision=0.25,
        robot_target_qpos=0.3,
    )
    return SimpleNamespace(reward_config=SimpleNamespace(scales=scales))


def test_baseline_keeps_default_scales():
    cfg = make_cfg()
    assert apply_reward_overrides(cfg, "baseline") == {}
    assert cfg.reward_config.scales.box_target == 8.0
    assert cfg.reward_config.scales.robot_target_qpos == 0.3


def test_each_preset_changes_only_its_weight():
    expected = {
        "box_target_strong": ("box_target", 40.0),
        "qpos_strong": ("robot_target_qpos", 30.0),
        "box_target_weak": ("box_target", 4.0),
    }
    for name, (field, value) in expected.items():
        cfg = make_cfg()
        applied = apply_reward_overrides(cfg, name)
        assert applied == {field: value}
        assert getattr(cfg.reward_config.scales, field) == value
        others = set(vars(make_cfg().reward_config.scales)) - {field}
        for other in others:
            assert getattr(cfg.reward_config.scales, other) == getattr(make_cfg().reward_config.scales, other)


def test_unknown_name_does_nothing():
    cfg = make_cfg()
    assert apply_reward_overrides(cfg, "unknown") == {}
    assert apply_reward_overrides(cfg, None) == {}
    assert set(REWARD_OVERRIDES) == {"box_target_strong", "qpos_strong", "box_target_weak"}
