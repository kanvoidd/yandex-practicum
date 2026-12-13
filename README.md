# UR5e переносит чашку на тарелку

Финальный проект Physical AI. В MuJoCo обучается эксперт PPO, собираются
его демонстрации LeRobot v3 и проверяются модели Behavior Cloning.
Порядок экспериментов и состояние измерений описаны в [отчете](REPORT.md).
[Готовый ZIP для ревью](https://github.com/kanvoidd/yandex-practicum/blob/main/submission/ur5e-cup-plate-review.zip).

## Установка

Команды выполняются из корня репозитория на Linux или WSL2 с Python 3.12.

```bash
sudo apt-get update
sudo apt-get install -y python3.12-venv python3.12-dev libosmesa6 libgl1 libglfw3 ffmpeg build-essential linux-libc-dev
python3.12 -m venv .venv
source .venv/bin/activate
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-lock.txt
export MUJOCO_GL=osmesa
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2
python -m pytest -q
python -m physical_ai.scene_tools --robot ur5e --task cup_plate --snapshot runs/scene.png
python -m physical_ai.rl --robot ur5e --task cup_plate --out runs/smoke_rl --total-steps 64 --n-steps 32 --n-envs 1
```

Для запуска в контейнере используется `./scripts/run_container.sh`.
Описание условий задачи и ручные команды есть в [задании](ASSIGNMENT.md),
параметры симулятора приведены в [справочнике](MUJOCO_GUIDE.md).

## Эксперименты

```bash
python scripts/cup_plate.py prepare
python scripts/cup_plate.py ppo
python scripts/cup_plate.py bc
python scripts/cup_plate.py package
```

`prepare` записывает настройки измененных сцен, второй рецепт PPO и список
эпизодов для абляции. `ppo` запускает официальный рецепт и измененную
финальную стадию. При сравнении повторно используются общие предыдущие
стадии. Для продолжения прерванного PPO повторите ту же команду.
Если оба варианта не проходят порог 40 успехов из 50, запускается
дополнительное обучение с более плавным переходом между стартами.
Этот прогон можно продолжить отдельно командой `python scripts/cup_plate.py recovery`.
Эксперимент с дополнительной наградой за удержание чашки запускается
командой `python -m scripts.guided_ppo` после получения
`runs/cup_plate/ppo_recovery/phase_174/last.zip`. Для остановки на конкретной
учебной фазе передайте, например, `--through 150`.
Команда `python -m scripts.guided_ppo --approach` продолжает со стадии
`ppo_guided/phase_064` и добавляет награду за подход и подбор чашки.

Доступен прогон с переносом весов из репозитория-примера. В его архиве
исходный файл находится в `runs/ur5e/cup_plate/expert/last.zip`.
Укажите путь к этому файлу для повторения дообучения:

```bash
python -m scripts.finetune_ppo --source path/to/last.zip
```

`bc` проверяет допуск эксперта на измененных сценах, собирает LeRobot v3,
обучает четыре варианта BC и проводит оценки. Чтобы продолжить остановленную
серию оценок после обучения, запустите `python scripts/cup_plate.py evaluate`.
Совпадающие готовые измерения переиспользуются. `package` проверяет загрузку
четырех моделей и собирает `runs/cup_plate/ur5e-cup-plate-review.zip`.

| Что сохраняется | Путь |
| --- | --- |
| Команды, время и сообщения | `runs/cup_plate/logs/` |
| Сцены и оценки по эпизодам | `runs/cup_plate/{scenes,eval}/` |
| Демонстрации | `data/ur5e/cup_plate/` |
| Снимки политик, кривые и сводки | `runs/cup_plate/` |

Среда, обучение и базовые конфигурации взяты из [шаблона Практикума](https://github.com/yandex-praktikum/ap-physicalai-final).
Лицензии исходных моделей и ресурсов перечислены в [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
