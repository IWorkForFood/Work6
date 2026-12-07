"""
Независимая оценка политик (этапы 5-6 задания).

Сравниваем три контроллера на ОДИНАКОВЫХ тестовых seed, которых не было
при обучении, при ЕДИНОЙ конфигурации оценки local_ratio=0.5, N=3, max_cycles=50
(так требует задание: разница в наградах тогда объясняется поведением
политик, а не разной формулой награды):

    * Random          — случайные действия;
    * PPO режим 1      — политика, обученная при local_ratio=0.0;
    * PPO режим 2      — политика, обученная при local_ratio=0.5.

Для каждого — средняя награда эпизода (на агента), покрытие целей, столкновения.
Результат: results/eval_table.csv и график results/eval_rewards.png.
"""

import argparse
import os
import numpy as np
import pandas as pd
import torch

from env_utils import make_raw_env
from metrics import step_metrics

# тестовые seed (не пересекаются с baseline [11..15] и обучением)
TEST_SEEDS = list(range(2101, 2111))  # 10 эпизодов
EVAL_LOCAL_RATIO = 0.5


def load_module(checkpoint_dir):
    """Загружает обученную общую политику (RLModule) из сохранённого чекпоинта.."""
    from ray.rllib.core.rl_module.rl_module import RLModule
    module_path = os.path.abspath(os.path.join(
        checkpoint_dir, "learner_group", "learner", "rl_module", "shared"
    ))
    return RLModule.from_checkpoint(module_path)


def ppo_action(module, obs):
    """Детерминированное действие политики для одного наблюдения."""
    batch = {"obs": torch.from_numpy(np.asarray(obs, dtype=np.float32)).unsqueeze(0)}
    out = module.forward_inference(batch)                   # результат интерференса для конкретного наблюдения
    logits = out["action_dist_inputs"].detach().numpy()[0]  # получаем вектор логитов
    return int(np.argmax(logits))  # argmax = жадный выбор - выбираем действие с максимальной вероятностью


def run_episode(env, seed, policy):
    """policy(obs)->action или None (случайные действия). Возвращает метрики."""
    obs, _ = env.reset(seed=seed)
    cov_list, coll_total, reward_sum = [], 0, 0.0
    n_agents = len(env.agents)

    c, k = step_metrics(env)
    cov_list.append(c)
    coll_total += k

    while env.agents:
        if policy is None:
            actions = {a: env.action_space(a).sample() for a in env.agents}
        else:
            actions = {a: policy(obs[a]) for a in env.agents}
        obs, rewards, term, trunc, _ = env.step(actions)
        reward_sum += sum(rewards.values())
        c, k = step_metrics(env)
        cov_list.append(c)
        coll_total += k

    return reward_sum / n_agents, float(np.mean(cov_list)), coll_total


def evaluate(name, policy):
    env = make_raw_env(EVAL_LOCAL_RATIO)
    rows = []
    for s in TEST_SEEDS:
        r, cov, coll = run_episode(env, s, policy)
        rows.append({"policy": name, "seed": s, "reward": r,
                     "coverage": cov, "collisions": coll})
    env.close()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt1", default="results/ppo_lr00/checkpoint",
                    help="модель режима 1 (local_ratio=0.0)")
    ap.add_argument("--ckpt2", default="results/ppo_lr05/checkpoint",
                    help="модель режима 2 (local_ratio=0.5)")
    args = ap.parse_args()

    m1 = load_module(args.ckpt1)
    m2 = load_module(args.ckpt2)

    all_rows = []
    all_rows += evaluate("Random", None)
    all_rows += evaluate("PPO режим1 (lr=0.0)", lambda o: ppo_action(m1, o))
    all_rows += evaluate("PPO режим2 (lr=0.5)", lambda o: ppo_action(m2, o))

    df = pd.DataFrame(all_rows)
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/eval_raw.csv", index=False)

    # сводная таблица: среднее по эпизодам (с указанием, что это именно среднее)
    summary = df.groupby("policy", sort=False).agg(
        reward_mean=("reward", "mean"),
        reward_std=("reward", "std"),
        coverage_mean=("coverage", "mean"),
        collisions_mean=("collisions", "mean"),
    ).reset_index()
    summary.to_csv("results/eval_table.csv", index=False)

    print("\n=== Сводная таблица (среднее по 10 эпизодам, local_ratio=0.5) ===")
    print(summary.to_string(index=False))

    _plot(df, summary)
    print("\nСохранено: results/eval_table.csv, results/eval_rewards.png")


def _plot(df, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    metrics = [
        ("reward", "Средняя награда (Чем больше, тем лучше)"),
        ("coverage", "Покрытие целей (Чем меньше, тем лучше)"),
        ("collisions", "Столкновения (Чем меньше, тем лучше)"),
    ]
    names = summary["policy"].tolist()
    colors = ["#888888", "#1f77b4", "#2ca02c"]
    for ax, (col, title) in zip(axes, metrics):
        means = [df[df.policy == n][col].mean() for n in names]
        ax.bar(range(len(names)), means, color=colors)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(["Random", "PPO\nlr=0.0", "PPO\nlr=0.5"])
        ax.set_title(title)
    fig.suptitle("Оценка при local_ratio=0.5 (10 общих тестовых seed)")
    fig.tight_layout()
    fig.savefig("results/eval_rewards.png", dpi=120)


if __name__ == "__main__":
    main()
