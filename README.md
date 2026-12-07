# Практическая работа 6 — Вариант Б (тема Б1)
## Исследование кооперации агентов в среде Simple Spread (MPE2 + Ray RLlib)

```bash
# из каталога проекта W-6
python3.13 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

# шаг 1. Точка отсчёта: случайный агент на 5 seed
.venv/bin/python random_baseline.py

# шаг 2. Обучение двух режимов (одинаковый бюджет и seed!)
.venv/bin/python train.py --local_ratio 0.0 --timesteps 1000000 --seed 42 --out results/ppo_lr00
.venv/bin/python train.py --local_ratio 0.5 --timesteps 1000000 --seed 42 --out results/ppo_lr05

# шаг 3. График кривых обучения
.venv/bin/python plot_training.py

# шаг 4. Честная оценка всех трёх контроллеров (local_ratio=0.5, 10 тестовых seed)
.venv/bin/python evaluate.py
```
