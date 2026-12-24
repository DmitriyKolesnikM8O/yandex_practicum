"""Последовательный запуск пяти опытов и оценки политик.

Скрипт рассчитан на чистую копию проекта внутри GPU-контейнера: он обучает
те опыты, для которых ещё нет успешного статуса, затем записывает видео и
лог инференса. Готовые данные (results/, logs/) не перезаписываются, а
текстовые отчёты и сводные таблицы скрипт не формирует.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"

# имя опыта -> дополнительные флаги train.py
EXPERIMENTS: list[tuple[str, list[str]]] = [
    ("baseline", []),
    ("num_envs_2048", ["--num_envs", "2048"]),
    ("box_target_strong", []),
    ("qpos_strong", []),
    ("box_target_weak", []),
]


def read_status(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def write_status(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def run_logged(command: list[str], log_path: Path) -> int:
    """Выполнить команду, дублируя stdout/stderr в файл журнала."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
            log.flush()
        return proc.wait()


def training_done(name: str, status: dict) -> bool:
    checkpoint = LOGS / name / "model_1000.pt"
    log = RESULTS / name / "train.txt"
    return status.get("train_exit") == 0 and checkpoint.exists() and log.exists()


def evaluation_done(name: str, status: dict) -> bool:
    log = RESULTS / name / "inference.txt"
    video = RESULTS / name / "video.mp4"
    return status.get("inference_exit") == 0 and log.exists() and video.exists()


def process_experiment(name: str, extra_flags: list[str]) -> None:
    run_dir = RESULTS / name
    run_dir.mkdir(parents=True, exist_ok=True)
    status_path = run_dir / "status.json"
    status = read_status(status_path)
    started = time.time()

    if training_done(name, status):
        print(f"[{name}] обучение уже есть, пропускаю.")
    else:
        cmd = [sys.executable, "-u", "train.py", "--exp_name", name, *extra_flags]
        print(f"[{name}] запуск: {' '.join(cmd)}")
        code = run_logged(cmd, run_dir / "train.txt")
        status["train_exit"] = code
        status["seconds"] = round(time.time() - started, 2)
        write_status(status_path, status)
        if code != 0:
            status["status"] = f"ошибка обучения ({code})"
            write_status(status_path, status)
            print(f"[{name}] обучение упало с кодом {code}; перехожу к следующему.")
            return

    if evaluation_done(name, status):
        print(f"[{name}] инференс уже есть, пропускаю.")
    else:
        checkpoint = LOGS / name / "model_1000.pt"
        video = run_dir / "video.mp4"
        cmd = [
            sys.executable, "-u", "inference.py",
            "--checkpoint", str(checkpoint),
            "--episodes", "10",
            "--seed", "42",
            "--record", str(video),
        ]
        print(f"[{name}] запуск: {' '.join(cmd)}")
        code = run_logged(cmd, run_dir / "inference.txt")
        status["inference_exit"] = code
        write_status(status_path, status)
        if code != 0:
            status["status"] = f"ошибка инференса ({code})"
            write_status(status_path, status)
            print(f"[{name}] инференс упал с кодом {code}.")
            return

    status["status"] = "выполнено"
    write_status(status_path, status)
    print(f"[{name}] готово.")


def show_existing_summary() -> None:
    """Напечатать уже сохранённые метрики, если они есть (только чтение)."""
    metrics = RESULTS / "metrics.json"
    if not metrics.exists():
        return
    rows = json.loads(metrics.read_text(encoding="utf-8"))
    print("\nСохранённые результаты:")
    print(f"{'опыт':<20} {'mean_reward':>12} {'SR':>5} {'захваты':>8}")
    for row in rows:
        reward = row.get("mean_reward")
        reward_text = f"{reward:.2f}" if isinstance(reward, (int, float)) else "—"
        print(f"{row.get('experiment', '?'):<20} {reward_text:>12} "
              f"{str(row.get('sr', '—')) + '/10':>5} "
              f"{str(row.get('grasps', '—')) + '/10':>8}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Запуск серии опытов PandaPickCube")
    parser.add_argument("--only", action="append", default=None,
                        help="Имя одного или нескольких опытов; по умолчанию все пять")
    parser.add_argument("--dry-run", action="store_true",
                        help="Только показать, какие шаги будут выполнены")
    args = parser.parse_args()

    selected = EXPERIMENTS
    if args.only:
        wanted = set(args.only)
        selected = [item for item in EXPERIMENTS if item[0] in wanted]
        unknown = wanted - {item[0] for item in selected}
        if unknown:
            parser.error("неизвестные опыты: " + ", ".join(sorted(unknown)))

    if args.dry_run:
        for name, flags in selected:
            status = read_status(RESULTS / name / "status.json")
            print(f"{name}: обучение={'есть' if training_done(name, status) else 'нужно'}, "
                  f"инференс={'есть' if evaluation_done(name, status) else 'нужно'}")
        return

    for name, flags in selected:
        process_experiment(name, flags)

    show_existing_summary()


if __name__ == "__main__":
    main()
