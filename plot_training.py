"""
График кривых обучения обоих режимов на одной картинке (этап 6).

Берёт train_curve.csv из каждого каталога обучения и строит
зависимость средней награды эпизода от числа пройденных шагов среды.
Результат: results/training_curves.png
"""

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = [
    ("results/ppo_lr00/train_curve.csv", "PPO режим1 (local_ratio=0.0)", "#1f77b4"),
    ("results/ppo_lr05/train_curve.csv", "PPO режим2 (local_ratio=0.5)", "#2ca02c"),
]


def main():
    plt.figure(figsize=(8, 5))
    for path, label, color in RUNS:
        if not os.path.exists(path):
            print(f"пропуск (нет файла): {path}")
            continue
        df = pd.read_csv(path)
        plt.plot(df.env_steps, df.episode_return_mean, label=label, color=color)
    plt.xlabel("Шаги среды (env steps)")
    plt.ylabel("Средняя награда эпизода (сумма по 3 агентам)")
    plt.title("Кривые обучения PPO в Simple Spread")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/training_curves.png", dpi=120)
    print("Сохранено: results/training_curves.png")


if __name__ == "__main__":
    main()
