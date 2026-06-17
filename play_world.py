"""
play_world.py — прохождение всего мира подряд
Использует отдельную модель для каждого уровня если есть.
Запуск: python play_world.py --world 1
"""

import argparse
import numpy as np
import torch
import time
import cv2
import os
from collections import deque

from env_wrapper import SPEEDRUN_ACTIONS, _safe_reset, _safe_step
from ppo_agent import PPOAgent
from utils import load_checkpoint

try:
    import gym_super_mario_bros
    from nes_py.wrappers import JoypadSpace
    NES_AVAILABLE = True
except ImportError:
    NES_AVAILABLE = False


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--world",      type=int, default=1)
    p.add_argument("--stages",     type=int, default=4)
    p.add_argument("--attempts",   type=int, default=5)
    p.add_argument("--delay",      type=float, default=0.02)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    # Можно явно указать модели для каждого уровня
    p.add_argument("--model_1", type=str, default=None, help="Модель для уровня 1")
    p.add_argument("--model_2", type=str, default=None, help="Модель для уровня 2")
    p.add_argument("--model_3", type=str, default=None, help="Модель для уровня 3")
    p.add_argument("--model_4", type=str, default=None, help="Модель для уровня 4")
    return p.parse_args()


def find_checkpoint(args, world, stage):
    """Ищет лучший чекпоинт для конкретного уровня."""
    # 1. Явно указанная модель через аргументы
    explicit = getattr(args, f"model_{stage}", None)
    if explicit and os.path.exists(explicit):
        return explicit

    # 2. best_{world}-{stage}.pt
    path = os.path.join(args.checkpoint_dir, f"best_{world}-{stage}.pt")
    if os.path.exists(path):
        return path

    # 3. best.pt (последняя)
    path = os.path.join(args.checkpoint_dir, "best.pt")
    if os.path.exists(path):
        return path

    return None


def load_agent(checkpoint_path, device):
    agent = PPOAgent(
        obs_shape=(4, 84, 84),
        n_actions=len(SPEEDRUN_ACTIONS),
        device=str(device)
    )
    update = load_checkpoint(agent, checkpoint_path)
    agent.policy.eval()
    return agent, update


def preprocess(obs_raw, frames):
    gray = cv2.cvtColor(obs_raw, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
    frames.append(resized)
    return np.stack(list(frames), axis=0).astype(np.float32) / 255.0


def run_stage(env, agent, device, deterministic, delay, attempt):
    from torch.distributions import Categorical

    frames = deque([np.zeros((84, 84), dtype=np.uint8)] * 4, maxlen=4)
    obs_raw = _safe_reset(env)
    obs = preprocess(obs_raw, frames)

    done = False
    total_reward = 0.0
    step = 0
    max_x = 0

    print(f"  Попытка {attempt}: ", end="", flush=True)

    while not done:
        env.render()

        obs_t = torch.FloatTensor(obs[np.newaxis]).to(device)
        with torch.no_grad():
            logits, _ = agent.policy(obs_t)
            if deterministic:
                action = logits.argmax(dim=-1).item()
            else:
                action = Categorical(logits=logits).sample().item()

        total_step_reward = 0.0
        info = {}
        for _ in range(4):
            obs_raw, reward, done, info = _safe_step(env, action)
            env.render()
            total_step_reward += reward
            if done:
                break

        obs = preprocess(obs_raw, frames)
        total_reward += total_step_reward
        step += 1
        max_x = max(max_x, info.get("x_pos", 0))

        if delay > 0:
            time.sleep(delay)

    flag = info.get("flag_get", False)
    print("✓ ПРОЙДЕН!" if flag else f"✗ x={max_x}")
    return flag, total_reward, max_x, info.get("time", 0)


def play_world(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not NES_AVAILABLE:
        print("gym-super-mario-bros не установлен!")
        return

    print(f"\n{'='*55}")
    print(f"  ПРОХОЖДЕНИЕ WORLD {args.world} — {args.stages} уровня")
    print(f"{'='*55}")

    # Показываем какие модели будут использованы
    print("\nМодели для каждого уровня:")
    for stage in range(1, args.stages + 1):
        ckpt = find_checkpoint(args, args.world, stage)
        name = os.path.basename(ckpt) if ckpt else "НЕ НАЙДЕНА"
        print(f"  {args.world}-{stage}: {name}")
    print()

    world_start = time.time()
    world_results = []

    for stage in range(1, args.stages + 1):
        print(f"┌─ УРОВЕНЬ {args.world}-{stage} {'─'*38}")

        # Загружаем нужную модель для этого уровня
        ckpt = find_checkpoint(args, args.world, stage)
        if ckpt is None:
            print(f"└─ ❌ Чекпоинт не найден, пропускаем\n")
            world_results.append({"stage": stage, "passed": False, "best_x": 0, "best_reward": 0})
            continue

        agent, update = load_agent(ckpt, device)
        print(f"  Модель: {os.path.basename(ckpt)} (update={update})")

        env = gym_super_mario_bros.make(f"SuperMarioBros-{args.world}-{stage}-v0")
        env = JoypadSpace(env, SPEEDRUN_ACTIONS)

        stage_start = time.time()
        passed = False
        best_x = 0
        best_reward = 0

        for attempt in range(1, args.attempts + 1):
            flag, reward, x_pos, time_left = run_stage(
                env, agent, device,
                deterministic=args.deterministic,
                delay=args.delay,
                attempt=attempt,
            )
            best_x = max(best_x, x_pos)
            best_reward = max(best_reward, reward)

            if flag:
                passed = True
                elapsed = time.time() - stage_start
                print(f"└─ ✅ Пройден с {attempt}-й попытки за {elapsed:.1f}с | reward={reward:.0f} | время={time_left}\n")
                break

        if not passed:
            print(f"└─ ❌ Не пройден за {args.attempts} попыток | макс x={best_x}\n")

        world_results.append({
            "stage": stage,
            "passed": passed,
            "best_x": best_x,
            "best_reward": best_reward,
        })

        env.close()

        if stage < args.stages:
            print("  Следующий уровень через 2 секунды...\n")
            time.sleep(2)

    # Итог
    world_time = time.time() - world_start
    passed_count = sum(r["passed"] for r in world_results)

    print(f"\n{'='*55}")
    print(f"  ИТОГ — World {args.world}")
    print(f"{'='*55}")
    for r in world_results:
        icon = "✅" if r["passed"] else "❌"
        print(f"  {icon} {args.world}-{r['stage']}  |  X: {r['best_x']}  |  Reward: {r['best_reward']:.0f}")
    print(f"{'─'*55}")
    print(f"  Пройдено: {passed_count}/{args.stages} уровней")
    print(f"  Время: {world_time:.0f}с")
    if passed_count == args.stages:
        print(f"\n  🏆 WORLD {args.world} ПОЛНОСТЬЮ ПРОЙДЕН!")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    args = parse_args()
    play_world(args)
