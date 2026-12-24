"""Построить сводную таблицу эпизодов основной серии из журналов inference.txt.

Исходные файлы не изменяются; результат сохраняется в results/episodes.csv
в том же формате, что и episodes.csv второй серии (series_t4).
"""

from __future__ import annotations

import csv
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

EXPERIMENTS = [
    "baseline",
    "num_envs_2048",
    "box_target_strong",
    "qpos_strong",
    "box_target_weak",
]

EPISODE_LINE = re.compile(
    r"Эпизод (\d+)/10: reward = ([\d.]+), захват: (.), успех: (.) "
    r"\(расстояние до цели = ([\d.]+) м"
)
COLUMNS = ["name", "seed", "grasp", "success", "distance_m", "reward"]


def parse_inference(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    rows = []
    for number, reward, grasp_mark, success_mark, distance in EPISODE_LINE.findall(text):
        index = int(number)
        rows.append({
            "seed": 41 + index,
            "grasp": grasp_mark == "✔",
            "success": success_mark == "✔",
            "distance_m": float(distance),
            "reward": float(reward),
        })
    if [row["seed"] for row in rows] != list(range(42, 52)):
        raise ValueError(f"{path}: не найдены 10 эпизодов с seed 42..51")
    return rows


def collect() -> list[dict]:
    table = []
    for name in EXPERIMENTS:
        for row in parse_inference(RESULTS / name / "inference.txt"):
            table.append({"name": name, **row})
    return table


def main() -> None:
    table = collect()
    target = RESULTS / "episodes.csv"
    with target.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(table)

    print("name                 SR   lifts  median_cm  failed_seeds")
    for name in EXPERIMENTS:
        rows = [row for row in table if row["name"] == name]
        successes = sum(row["success"] for row in rows)
        lifts = sum(row["grasp"] for row in rows)
        median_cm = round(statistics.median(row["distance_m"] for row in rows) * 100, 2)
        failed = [row["seed"] for row in rows if not row["success"]]
        print(f"{name:<20} {successes}/10 {lifts:>4}/10 {median_cm:>10.2f}  {failed or '-'}")
    print(f"Сохранено: {target.relative_to(ROOT)} ({len(table)} строк)")


if __name__ == "__main__":
    main()
