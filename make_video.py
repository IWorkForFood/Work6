"""
Наглядная анимация поведения трёх контроллеров в среде Simple Spread.

Прогоняет НА ОДНОМ И ТОМ ЖЕ seed три контроллера:
    * Random          — случайные действия;
    * PPO режим 1      — политика, обученная при local_ratio=0.0;
    * PPO режим 2      — политика, обученная при local_ratio=0.5,
рисует их кадры В ОДИН РЯД с подписями и счётчиком столкновений, и
склеивает в GIF. Это даёт "живую" картинку к цифрам из evaluate.py:
видно, что при lr=0.0 агенты налезают друг на друга, а при lr=0.5
аккуратно расходятся по целям.

Оценка идёт при том же EVAL_LOCAL_RATIO=0.5, что и в evaluate.py, —
условия для всех одинаковые.

Запуск:
    .venv/bin/python make_video.py                # seed по умолчанию
    .venv/bin/python make_video.py --seed 2103 --fps 10
Результат: results/agents_demo.gif
"""

import argparse
import os
import numpy as np
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

from env_utils import make_raw_env
from metrics import step_metrics
from evaluate import load_module, ppo_action, EVAL_LOCAL_RATIO


def _font(size):
    """Шрифт с поддержкой кириллицы (DejaVu Sans из matplotlib)."""
    try:
        from matplotlib import font_manager
        return ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)
    except Exception:
        return ImageFont.load_default()


def run_episode_frames(local_ratio, seed, policy):
    """Играет один эпизод с рендерингом.

    Возвращает список (frame_rgb, cumulative_collisions) по шагам.
    policy(obs)->action или None (случайные действия).
    """
    env = make_raw_env(local_ratio, render_mode="rgb_array")
    obs, _ = env.reset(seed=seed)

    frames, coll_total = [], 0
    _, k = step_metrics(env)
    coll_total += k
    frames.append((np.asarray(env.render()), coll_total))

    while env.agents:
        if policy is None:
            actions = {a: env.action_space(a).sample() for a in env.agents}
        else:
            actions = {a: policy(obs[a]) for a in env.agents}
        obs, _, _, _, _ = env.step(actions)
        _, k = step_metrics(env)
        coll_total += k
        frames.append((np.asarray(env.render()), coll_total))

    env.close()
    return frames


def _panel(frame, name, collisions, step, total_steps, font_name, font_sub):
    """Один кадр-панель: сверху подпись контроллера, снизу счётчики."""
    header, footer, pad = 54, 34, 6
    fh, fw = frame.shape[:2]
    canvas = Image.new("RGB", (fw + 2 * pad, header + fh + footer), "white")
    canvas.paste(Image.fromarray(frame), (pad, header))
    d = ImageDraw.Draw(canvas)

    cx = (fw + 2 * pad) // 2
    d.text((cx, 8), name, fill="black", font=font_name, anchor="mt")
    d.text((cx, 32), f"шаг {step}/{total_steps}", fill="#555555",
           font=font_sub, anchor="mt")
    col = "#c0392b" if collisions else "#27ae60"
    d.text((cx, header + fh + 6), f"столкновений: {collisions}",
           fill=col, font=font_sub, anchor="mt")
    return np.asarray(canvas)


def compose(runs, out_path, fps, title):
    """runs: список (name, frames) одинаковой длины -> GIF в ряд."""
    font_title = _font(22)
    font_name = _font(20)
    font_sub = _font(16)

    n_steps = len(runs[0][1]) - 1
    title_h, gap = 40, 12
    out_frames = []

    for t in range(len(runs[0][1])):
        panels = []
        for name, frames in runs:
            frame, coll = frames[t]
            panels.append(_panel(frame, name, coll, t, n_steps,
                                  font_name, font_sub))
        ph = panels[0].shape[0]
        pw = sum(p.shape[1] for p in panels) + gap * (len(panels) - 1)

        canvas = Image.new("RGB", (pw, title_h + ph), "white")
        x = 0
        for p in panels:
            canvas.paste(Image.fromarray(p), (x, title_h))
            x += p.shape[1] + gap
        d = ImageDraw.Draw(canvas)
        d.text((pw // 2, 10), title, fill="black", font=font_title, anchor="mt")
        out_frames.append(np.asarray(canvas))

    # задержать первый и последний кадр, чтобы было видно старт и итог
    out_frames = [out_frames[0]] * fps + out_frames + [out_frames[-1]] * (2 * fps)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    imageio.mimsave(out_path, out_frames, duration=1000 / fps, loop=0)
    return len(out_frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default= 2101,
                    help="тестовый seed (по умолчанию из диапазона оценки)")
    ap.add_argument("--ckpt1", default="results/ppo_lr00/checkpoint")
    ap.add_argument("--ckpt2", default="results/ppo_lr05/checkpoint")
    ap.add_argument("--out", default="results/agents_demo.gif")
    ap.add_argument("--fps", type=int, default=10)
    args = ap.parse_args()

    print("Загружаю обученные модели...")
    m1 = load_module(args.ckpt1)
    m2 = load_module(args.ckpt2)

    print(f"Прогоняю эпизоды на seed={args.seed} (local_ratio={EVAL_LOCAL_RATIO})...")
    runs = [
        ("Random", run_episode_frames(EVAL_LOCAL_RATIO, args.seed, None)),
        ("PPO lr=0.0 (чистая кооперация)",
         run_episode_frames(EVAL_LOCAL_RATIO, args.seed, lambda o: ppo_action(m1, o))),
        ("PPO lr=0.5 (есть личный штраф)",
         run_episode_frames(EVAL_LOCAL_RATIO, args.seed, lambda o: ppo_action(m2, o))),
    ]

    title = f"Simple Spread — один seed={args.seed}, оценка при local_ratio={EVAL_LOCAL_RATIO}"
    n = compose(runs, args.out, args.fps, title)

    print(f"\nГотово: {args.out}  ({n} кадров, {args.fps} fps)")
    for name, frames in runs:
        print(f"  {name:32s} итого столкновений за эпизод: {frames[-1][1]}")


if __name__ == "__main__":
    main()
