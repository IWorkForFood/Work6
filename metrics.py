"""
Метрики кооперативного поведения для среды Simple Spread (MPE2).

В Simple Spread есть 3 агента и 3 цели (landmarks). Хорошая команда:
  1) распределяется по целям (каждую цель "накрывает" свой агент);
  2) не сталкивается друг с другом.

Среда сама по себе отдаёт только награду. Задание требует посчитать
хотя бы одну содержательную характеристику совместного поведения,
поэтому мы считаем их напрямую из координат агентов и целей.

Два показателя:
  * coverage (покрытие целей) — сумма расстояний от каждой цели
    до ближайшего агента. ЧЕМ МЕНЬШЕ, ТЕМ ЛУЧШЕ (цели накрыты плотнее).
  * collisions (столкновения) — сколько пар агентов за шаг оказались
    ближе суммы своих радиусов. ЧЕМ МЕНЬШЕ, ТЕМ ЛУЧШЕ.
"""

import numpy as np


def _positions(env):
    """Достаёт абсолютные координаты агентов и целей из "мира" среды."""
    world = env.unwrapped.world
    agents = np.array([a.state.p_pos for a in world.agents], dtype=float)
    landmarks = np.array([l.state.p_pos for l in world.landmarks], dtype=float)
    sizes = np.array([a.size for a in world.agents], dtype=float)
    return agents, landmarks, sizes


def step_metrics(env):
    """Считает (coverage, collisions) для ТЕКУЩЕГО состояния среды.

    Вызывать после reset() и после каждого step().
    """
    agents, landmarks, sizes = _positions(env)

    # coverage: для каждой цели берём расстояние до ближайшего агента и суммируем
    coverage = 0.0
    for lp in landmarks:
        dists = np.linalg.norm(agents - lp, axis=1) # длина результирующего вектора(разность положения агента и точки) по теореме пифагора 
        coverage += dists.min()

    # collisions: перебираем пары агентов, считаем "близкие" пары
    collisions = 0
    n = len(agents)
    for i in range(n):
        for j in range(i + 1, n):
            if np.linalg.norm(agents[i] - agents[j]) < (sizes[i] + sizes[j]):
                collisions += 1

    return float(coverage), int(collisions)
