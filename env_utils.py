"""
Создание среды Simple Spread и её регистрация в Ray RLlib.

Фиксированная конфигурация задания:
    N = 3            (3 агента, 3 цели)
    max_cycles = 50  (длина эпизода в шагах)
    continuous_actions = False  (дискретные действия: стоять/4 направления)

Меняем только local_ratio — долю "личной" (локальной) части награды.
В Simple Spread награда каждого агента:
    reward = (1 - local_ratio) * global + local_ratio * local
где global = -(сумма расстояний от целей до ближайших агентов)  (общая цель),
    local  = -(число столкновений этого агента)                 (личный штраф).
"""

# В пакете MPE2 среда называется simple_spread_v4 (в старой PettingZoo была v3).
# Поведение и параметры те же, что требует задание.
from mpe2 import simple_spread_v4 as simple_spread

N = 3
MAX_CYCLES = 50


def make_raw_env(local_ratio, render_mode=None):
    """Чистая PettingZoo-среда (Parallel API) — для случайного запуска и оценки."""
    return simple_spread.parallel_env(
        N=N,
        local_ratio=local_ratio,
        max_cycles=MAX_CYCLES,
        continuous_actions=False,
        render_mode=render_mode,
    )


# --- регистрация в RLlib (нужно только для обучения) ---
def register(local_ratio, name="simple_spread"):
    from ray.tune.registry import register_env
    from ray.rllib.env.wrappers.pettingzoo_env import ParallelPettingZooEnv

    def _creator(_config):
        return ParallelPettingZooEnv(make_raw_env(local_ratio))

    register_env(name, _creator)
    return name
