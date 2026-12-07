"""
Обучение PPO (Ray RLlib, новый API stack) на Simple Spread.

Все три агента используют ОДНУ общую политику (parameter sharing):
один "мозг" управляет любым агентом. Это стандартный приём для
кооперативных сред — обучение идёт быстрее и политика симметрична.

Запуск:
    python train.py --local_ratio 0.0 --timesteps 200000 --out results/ppo_lr00
    python train.py --local_ratio 0.5 --timesteps 200000 --out results/ppo_lr05

Что сохраняется в каталоге --out:
    checkpoint/        — обученная модель (политика);
    train_curve.csv    — кривая обучения (шаги среды -> средняя награда).
Для сравниваемых запусков --timesteps и --seed одинаковые (условие задания).
"""

import argparse
import os
import csv

import ray
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.core.rl_module.rl_module import RLModuleSpec
from ray.rllib.core.rl_module.multi_rl_module import MultiRLModuleSpec

from env_utils import register

POLICY = "shared"  # имя единственной (общей) политики


def build_config(local_ratio, seed):
    env_name = register(local_ratio)

    config = (
        PPOConfig()
        .environment(env_name)
        .framework("torch")
        .multi_agent(
            # одна политика на всех агентов -> parameter sharing
            policies={POLICY},
            policy_mapping_fn=lambda agent_id, *a, **kw: POLICY,
        )
        .rl_module(
            rl_module_spec=MultiRLModuleSpec(
                rl_module_specs={POLICY: RLModuleSpec()}
            )
        )
        .env_runners(num_env_runners=4, rollout_fragment_length="auto")
        .learners(num_learners=0)  # обучаем локально (без GPU)
        .training(
            train_batch_size=4000,
            minibatch_size=512,
            num_epochs=10,
            lr=5e-4,
            gamma=0.95,
            lambda_=0.95,
            entropy_coeff=0.01,
        )
        .debugging(seed=seed)
    )
    return config


def get_metric(result, *keys, default=0):
    """Достаёт значение из вложенного словаря результатов RLlib."""
    for k in keys:                      # перебираем варианты ключей по очереди
        cur = result
        for part in k.split("/"):       # "env_runners/episode_return_mean" -> ["env_runners","episode_return_mean"]
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]         # спускаемся на уровень вниз в словаре
            else:
                cur = None              # этого пути нет -> пробуем следующий ключ
                break
        if cur is not None:
            return cur                  # нашли -> возвращаем
    return default                      # ничего не нашли -> 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local_ratio", type=float, required=True)
    ap.add_argument("--timesteps", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ray.init(ignore_reinit_error=True, log_to_driver=False, include_dashboard=False)

    algo = build_config(args.local_ratio, args.seed).build_algo()

    curve = []
    steps = 0
    it = 0
    while steps < args.timesteps:
        result = algo.train()   #  возвращает один большой вложенный словарь (Python dict) со всей статистикой за эту итерацию обучения. 
                                # Из него код достаёт всего два числа (steps и ret), но внутри там десятки значений.
        it += 1
        steps = get_metric(                                #  Достаём число пройденных шагов
            result,
            "num_env_steps_sampled_lifetime",
            "env_runners/num_env_steps_sampled_lifetime",
        )
        ret = get_metric(                                  # Достаём среднюю награду за эпизод
            result,
            "env_runners/episode_return_mean",
            "episode_return_mean",
        )
        steps = int(steps)
        curve.append((steps, ret)) # копим это для кривой обучения
        print(f"[lr={args.local_ratio}] iter={it:3d}  steps={steps:7d}  "
              f"episode_return_mean={float(ret):8.2f}")

    # сохраняем модель
    ckpt_dir = os.path.join(args.out, "checkpoint")
    algo.save_to_path(os.path.abspath(ckpt_dir))

    # сохраняем кривую обучения
    with open(os.path.join(args.out, "train_curve.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["env_steps", "episode_return_mean"])
        w.writerows(curve)

    print(f"\nГотово. Модель: {ckpt_dir}")
    print(f"Кривая обучения: {os.path.join(args.out, 'train_curve.csv')}")

    algo.stop()
    ray.shutdown()


if __name__ == "__main__":
    main()
