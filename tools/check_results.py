"""Сверка сохранённых результатов обеих серий с исходными журналами.

Только чтение: скрипт проверяет, что metrics.json/observations.csv основной
серии согласованы с inference.txt и status.json, а CSV второй серии (T4) —
с её episodes.csv и evidence/*/data.json.
"""

from __future__ import annotations

import csv
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
T4 = ROOT / "series_t4"

MAIN_EXPERIMENTS = [
    "baseline",
    "num_envs_2048",
    "box_target_strong",
    "qpos_strong",
    "box_target_weak",
]
EXPECTED_SCALES = {
    "baseline": {"box_target": 8.0, "gripper_box": 4.0,
                 "no_floor_collision": 0.25, "robot_target_qpos": 0.3},
    "num_envs_2048": {"box_target": 8.0, "gripper_box": 4.0,
                      "no_floor_collision": 0.25, "robot_target_qpos": 0.3},
    "box_target_strong": {"box_target": 40.0, "gripper_box": 4.0,
                          "no_floor_collision": 0.25, "robot_target_qpos": 0.3},
    "qpos_strong": {"box_target": 8.0, "gripper_box": 4.0,
                    "no_floor_collision": 0.25, "robot_target_qpos": 30.0},
    "box_target_weak": {"box_target": 4.0, "gripper_box": 4.0,
                        "no_floor_collision": 0.25, "robot_target_qpos": 0.3},
}

TOTAL_LINE = re.compile(
    r"Итого: захватов (\d+)/(\d+), success rate = (\d+)/(\d+), "
    r"средняя награда ([\d.]+)"
)
EPISODE_LINE = re.compile(
    r"Эпизод (\d+)/10: reward = ([\d.]+), захват: (.), успех: (.) "
    r"\(расстояние до цели = ([\d.]+) м"
)


def require(condition: bool, message: str, errors: list[str]) -> None:
    if not condition:
        errors.append(message)


def check_main_series(errors: list[str]) -> None:
    metrics = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
    by_name = {row["experiment"]: row for row in metrics}
    require(list(by_name) == MAIN_EXPERIMENTS, "metrics.json: неожиданный набор опытов", errors)

    with (RESULTS / "observations.csv").open(encoding="utf-8-sig") as fh:
        obs = {row["experiment"]: row for row in csv.DictReader(fh)}
    with (RESULTS / "episodes.csv").open(encoding="utf-8") as fh:
        episode_rows = list(csv.DictReader(fh))

    baseline_reward = None
    baseline_sr = None
    for name in MAIN_EXPERIMENTS:
        row = by_name[name]
        status = json.loads((RESULTS / name / "status.json").read_text(encoding="utf-8"))
        require(status.get("train_exit") == 0 and status.get("inference_exit") == 0,
                f"{name}: незавершённый статус", errors)
        require((ROOT / "logs" / name / "model_1000.pt").exists(),
                f"{name}: нет финального чекпоинта", errors)
        require((ROOT / "logs" / name / "config.json").exists(),
                f"{name}: нет config.json", errors)

        scales_path = ROOT / "logs" / name / "reward_scales.json"
        scales = json.loads(scales_path.read_text(encoding="utf-8"))
        require(scales == EXPECTED_SCALES[name], f"{name}: неожиданные веса награды", errors)

        text = (RESULTS / name / "inference.txt").read_text(encoding="utf-8")
        match = TOTAL_LINE.search(text)
        require(match is not None, f"{name}: не найдена итоговая строка инференса", errors)
        if match is None:
            continue
        grasps, total, successes, total2, mean_reward = match.groups()
        require(total == total2 == "10", f"{name}: не 10 эпизодов", errors)
        require(int(grasps) == row["grasps"], f"{name}: захваты не совпадают с metrics.json", errors)
        require(int(successes) == row["sr"], f"{name}: SR не совпадает с metrics.json", errors)

        episodes = EPISODE_LINE.findall(text)
        require(len(episodes) == 10, f"{name}: в inference.txt не 10 эпизодов", errors)
        saved = [ep for ep in episode_rows if ep["name"] == name]
        require(len(saved) == 10, f"{name}: в episodes.csv не 10 эпизодов", errors)
        for line, saved_row in zip(episodes, saved):
            number, reward, grip_mark, success_mark, distance = line
            require(abs(float(reward) - float(saved_row["reward"])) < 1e-9,
                    f"{name}: reward эпизода {number} не совпадает", errors)
            require(abs(float(distance) - float(saved_row["distance_m"])) < 1e-9,
                    f"{name}: distance эпизода {number} не совпадает", errors)
            require((grip_mark == "✔") == (saved_row["grasp"] == "True"),
                    f"{name}: grasp эпизода {number} не совпадает", errors)
            require((success_mark == "✔") == (saved_row["success"] == "True"),
                    f"{name}: success эпизода {number} не совпадает", errors)

        obs_row = obs[name]
        require(int(obs_row["sr"]) == row["sr"] and int(obs_row["grasps"]) == row["grasps"],
                f"{name}: observations.csv расходится с metrics.json", errors)
        require(abs(float(obs_row["mean_reward"]) - row["mean_reward"]) < 1e-6,
                f"{name}: mean_reward в observations.csv расходится", errors)

        if baseline_reward is None:
            baseline_reward, baseline_sr = row["mean_reward"], row["sr"]
        require(abs(row["delta_mean_reward"] - (row["mean_reward"] - baseline_reward)) < 1e-6,
                f"{name}: delta_mean_reward посчитан неверно", errors)
        require(row["delta_sr"] == row["sr"] - baseline_sr,
                f"{name}: delta_sr посчитан неверно", errors)


def check_t4_series(errors: list[str]) -> None:
    with (T4 / "metrics.csv").open(encoding="utf-8") as fh:
        metrics = list(csv.DictReader(fh))
    with (T4 / "episodes.csv").open(encoding="utf-8") as fh:
        episodes = list(csv.DictReader(fh))

    require(len(metrics) == 5, "series_t4/metrics.csv: должно быть 5 опытов", errors)
    for row in metrics:
        name = row["name"]
        eps = [ep for ep in episodes if ep["name"] == name]
        require(len(eps) == 10, f"T4/{name}: не 10 эпизодов", errors)
        successes = sum(ep["success"] == "True" for ep in eps)
        lifts = sum(ep["grasp"] == "True" for ep in eps)
        median_cm = round(statistics.median(float(ep["distance_m"]) for ep in eps) * 100, 2)
        require(int(row["successes"]) == successes, f"T4/{name}: successes не совпадают", errors)
        require(int(row["lifts"]) == lifts, f"T4/{name}: lifts не совпадают", errors)
        require(abs(float(row["median_cm"]) - median_cm) < 0.01,
                f"T4/{name}: median_cm не совпадает", errors)

        data_json = T4 / "evidence" / name / "data.json"
        require(data_json.exists(), f"T4/{name}: нет evidence/data.json", errors)
        if data_json.exists():
            data = json.loads(data_json.read_text(encoding="utf-8"))
            require(len(data.get("episodes", [])) == 10,
                    f"T4/{name}: в data.json не 10 эпизодов", errors)
            require(abs(float(data["mean_reward"]) - float(row["mean_reward"])) < 1e-6,
                    f"T4/{name}: mean_reward расходится с data.json", errors)


def main() -> int:
    errors: list[str] = []
    check_main_series(errors)
    check_t4_series(errors)
    if errors:
        print("Найдены несоответствия:")
        for item in errors:
            print(" -", item)
        return 1
    print("OK: основная серия (RTX) и вторая серия (T4) согласованы с журналами.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
