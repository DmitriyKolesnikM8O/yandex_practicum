# PandaPickCube: две независимые серии опытов PPO

Учебная работа по курсу «Physical AI» (Яндекс Практикум). На симуляторе MuJoCo Playground (`PandaPickCube`) проверяется, как число параллельных сред, бюджет обучения и веса слагаемых награды влияют на захват куба манипулятором Panda и его доставку к цели. Алгоритм — PPO (RSL-RL).

Проект объединяет две честные серии запусков на разном оборудовании: основную на NVIDIA RTX 4060 Ti в Docker (папка `results/`) и дополнительную на Tesla T4 в Google Colab (папка `series_t4/`). Они не смешиваются и не усредняются: у каждой свои таблицы и доказательства, а общие выводы сведены в отчёте.

## Итоги

### Основная серия — RTX 4060 Ti, Docker, 1001 итерация

| Запуск | Отличие от baseline | Train/mean_reward | SR | Медиана ошибки, см |
|---|---|---:|---:|---:|
| `baseline` | — | 1359.88 | 10/10 | 0.85 |
| `num_envs_2048` | 2048 сред вместо 4096 | 1376.69 | 10/10 | 0.65 |
| `box_target_strong` | вес `box_target` = 40.0 | 1033.43 | 0/10 | 38.55 |
| `qpos_strong` | вес `robot_target_qpos` = 30.0 | 4535.85 | 0/10 | 38.55 |
| `box_target_weak` | вес `box_target` = 4.0 | 976.69 | 10/10 | 0.60 |

### Вторая серия — Tesla T4, Colab

| Запуск | Отличие от baseline | Итераций | Train/mean_reward | SR | Медиана ошибки, см |
|---|---|---:|---:|---:|---:|
| `baseline` | — | 1001 | 1370.31 | 10/10 | 0.90 |
| `max_iters_500` | 500 итераций вместо 1001 | 500 | 732.28 | 0/10 | 27.80 |
| `box_target_strong` | вес `box_target` = 40.0 | 1001 | 775.57 | 0/10 | 37.25 |
| `qpos_strong` | вес `robot_target_qpos` = 30.0 | 1001 | 4536.51 | 0/10 | 38.55 |
| `box_target_half` | вес `box_target` = 4.0 | 1001 | 987.23 | 9/10 | 1.00 |

В обеих сериях успех — куб ближе 0,05 м к цели в конце эпизода (10 эпизодов, seed 42–51), подъём — куб выше 0,2 м. Сильное смещение веса награды в обоих случаях обнуляет SR; уменьшение веса `box_target` вдвое сохраняет доставку (10/10 и 9/10), а сокращение бюджета до 500 итераций приводит к подъёму без доставки.

**Подробный разбор:** [results/report.md](results/report.md). **Гипотеза самостоятельного опыта:** [results/hypothesis.md](results/hypothesis.md).

![Кривые обучения, основная серия](results/learning_curves.png)

![Кривые обучения, серия T4](series_t4/training.png)

## Организация проекта

```
train.py, inference.py        короткие обёртки командной строки
pandapick/                    settings.py, runtime.py, rewards.py, trainer.py, evaluator.py
tools/run_gpu.ps1, .cmd       запуск основной серии в GPU-контейнере
tools/run_suite.py            оркестратор пяти запусков (обучение + инференс)
tools/export_episodes.py      пересборка results/episodes.csv из журналов инференса
tools/check_results.py        сверка обеих серий с исходными журналами
docker/                       Dockerfile.gpu, Dockerfile.cpu, services.conf (Xvfb + VNC)
tests/                        проверки награды, среды и короткого обучения
results/                      основная серия: отчёт, метрики, episodes.csv, видео, журналы
logs/                         основная серия: config.json, reward_scales.json, tfevents, model_1000.pt
series_t4/                    вторая серия: metrics.csv, episodes.csv, curves.csv, training.png, evidence/
failed_attempts/              журнал первой неудачной попытки num_envs_2048
```

Веса награды задаются словарём `REWARD_OVERRIDES` в `pandapick/rewards.py` и применяются по `--exp_name`. Инференс всегда использует стандартную конфигурацию среды, поэтому награда на оценке сопоставима между опытами независимо от весов обучения.

## Повторный запуск

Для основной серии нужен Docker Desktop с NVIDIA GPU и запущенный Docker Engine. Из корня проекта в PowerShell:

```powershell
.\tools\run_gpu.cmd
```

Скрипт собирает образ `pandapick-gpu:local` (если его ещё нет), поднимает контейнер с папкой проекта в `/workspace` и вызывает `python3 tools/run_suite.py`. Опыты с уже готовыми журналами оркестратор пропускает; тексты отчётов и таблицы он не перегенерирует.

Отдельные команды (внутри настроенного окружения):

```bash
# кривые из TensorBoard
tensorboard --logdir logs/

# оценка одного чекпоинта
python3 inference.py --checkpoint logs/baseline/model_1000.pt \
    --episodes 10 --seed 42 --record results/baseline/video.mp4

# пересобрать таблицу эпизодов и проверить согласованность данных
python3 tools/export_episodes.py
python3 tools/check_results.py

# тесты
pytest tests/
```

Вторая серия выполнялась в Colab на Tesla T4 с версиями из [series_t4/requirements.txt](series_t4/requirements.txt); её итоговые CSV, график и архив доказательств лежат в `series_t4/`. Для воспроизведения на другой машине используйте те же параметры (`--max_iters 500`, веса из `pandapick/rewards.py`).
