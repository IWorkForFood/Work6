"""
Контрольная серия СЛУЧАЙНЫХ действий (этап 2 задания).

Запускаем случайного агента (каждый агент выбирает действие наугад)
на нескольких независимых seed и сохраняем:
  * награду эпизода (среднюю по агентам),
  * среднее покрытие целей за эпизод,
  * сумму столкновений за эпизод.

Результат — файл results/random_baseline.csv.
Это "точка отсчёта": обученные политики должны быть лучше случайных.
"""

import argparse
import os
import numpy as np
import pandas as pd

from env_utils import make_raw_env
from metrics import step_metrics

# seed для baseline (не используются при обучении и в тесте)
SEEDS = [11, 12, 13, 14, 15]


def run_episode(env, seed):
    obs, _ = env.reset(seed=seed)
    # метрика в стартовом состоянии
    cov_list, coll_total = [], 0
    c, k = step_metrics(env)
    cov_list.append(c)
    coll_total += k

    # копим сумму наград по всем агентам за все шаги
    reward_sum = 0.0
    n_agents = len(env.agents)

    while env.agents: # крутим, пока имеются активные агенты
        actions = {a: env.action_space(a).sample() for a in env.agents} # env.action_space(a) возвращает пространство действий
                            # 0 - стоять, 1 - влево, 2 - вправо, 3 - вниз, 4 - вверх
                            # .sample() - выбирает из них случайное

        obs, rewards, term, trunc, _ = env.step(actions) # obs- что каждый агент «видит» после шага (его новое состояние: позиции, скорости, 
                            # относительные координаты целей и других агентов)
                            # reward - награда каждого агента за этот шаг (в Simple Spread — минус расстояния до целей и штраф за столкновения)
                            # term - завершился ли агент «по правилам» среды (True/False);
                            # trunc (truncation) — обрезан ли эпизод по лимиту времени (max_cycles=50)
        reward_sum += sum(rewards.values())             
        c, k = step_metrics(env)
        cov_list.append(c)
        coll_total += k

    # награда эпизода в пересчёте на одного агента
    ep_reward = reward_sum / n_agents
    return ep_reward, float(np.mean(cov_list)), coll_total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local_ratio", type=float, default=0.5,
                    help="конфигурация оценки (как в тесте), по умолчанию 0.5")
    args = ap.parse_args()

    env = make_raw_env(args.local_ratio)
    rows = []
    for s in SEEDS:
        r, cov, coll = run_episode(env, s)
        rows.append({"seed": s, "reward": r, "coverage": cov, "collisions": coll})
        print(f"seed={s:3d}  reward={r:8.2f}  coverage={cov:6.3f}  collisions={coll}")
    env.close()

    df = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/random_baseline.csv", index=False)

    print("\nСреднее по seed:")
    print(f"  reward     = {df.reward.mean():8.2f}")
    print(f"  coverage   = {df.coverage.mean():6.3f}")
    print(f"  collisions = {df.collisions.mean():6.2f}")
    print("\nСохранено: results/random_baseline.csv")


if __name__ == "__main__":
    main()
