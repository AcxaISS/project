"""
evaluate.py — запуск обученного агента с рендером через nes-py
"""

import argparse
import numpy as np
import torch
import time

from env_wrapper import SPEEDRUN_ACTIONS, _safe_reset, _safe_step
from ppo_agent import PPOAgent
from utils import load_checkpoint

try:
    import gym_super_mario_bros
    from nes_py.wrappers import JoypadSpace
    NES_AVAILABLE = True
except ImportError:
    NES_AVAILABLE = False

import cv2
from collections import deque


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--world",      type=int, default=1)
    p.add_argument("--stage",      type=int, default=1)
    p.add_argument("--episodes",   type=int, default=3)
    p.add_argument("--deterministic", action="store_true", default=False)
    p.add_argument("--delay",      type=float, default=0.02,
                   help="Задержка между кадрами в секундах (0.02 = ~50fps)")
    return p.parse_args()


def preprocess(obs_raw, frames):
    """RGB (240,256,3) → стак 4 grayscale кадров (4,84,84)."""
    gray = cv2.cvtColor(obs_raw, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
    frames.append(resized)
    stacked = np.stack(list(frames), axis=0).astype(np.float32) / 255.0
    return stacked


def run_episode(env, agent, device, deterministic, delay, ep_num):
    from torch.distributions import Categorical

    frames = deque([np.zeros((84, 84), dtype=np.uint8)] * 4, maxlen=4)

    obs_raw = _safe_reset(env)
    obs = preprocess(obs_raw, frames)

    done = False
    total_reward = 0.0
    step = 0
    max_x = 0

    print(f"\nЭпизод {ep_num} — поехали!")

    while not done:
        # Рендерим кадр в окно nes-py
        env.render()

        obs_t = torch.FloatTensor(obs[np.newaxis]).to(device)
        with torch.no_grad():
            logits, _ = agent.policy(obs_t)
            if deterministic:
                action = logits.argmax(dim=-1).item()
            else:
                action = Categorical(logits=logits).sample().item()

        # Делаем 4 шага (skip frames) вручную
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
    print(
        f"  Reward: {total_reward:.1f} | "
        f"X-pos: {max_x} | "
        f"Шагов: {step} | "
        f"Флаг: {'✓' if flag else '✗'} | "
        f"Время: {info.get('time', 0)}"
    )
    return total_reward, max_x, flag


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not NES_AVAILABLE:
        print("gym-super-mario-bros не установлен!")
        return

    # Создаём RAW среду без обёрток — рендер сам управляем
    env = gym_super_mario_bros.make(f"SuperMarioBros-{args.world}-{args.stage}-v0")
    env = JoypadSpace(env, SPEEDRUN_ACTIONS)

    # Загружаем агента
    obs_shape = (4, 84, 84)
    n_actions = len(SPEEDRUN_ACTIONS)
    agent = PPOAgent(obs_shape=obs_shape, n_actions=n_actions, device=str(device))
    update = load_checkpoint(agent, args.checkpoint)
    agent.policy.eval()

    print(f"Чекпоинт загружен (update={update})")
    print(f"World {args.world}-{args.stage} | {'Детерминированный' if args.deterministic else 'Стохастический'} режим")
    print("Закрой окно игры чтобы остановить.\n")

    rewards, x_positions, flags = [], [], []

    try:
        for ep in range(args.episodes):
            r, x, f = run_episode(
                env, agent, device,
                deterministic=args.deterministic,
                delay=args.delay,
                ep_num=ep + 1,
            )
            rewards.append(r)
            x_positions.append(x)
            flags.append(f)
    except Exception as e:
        print(f"\nОстановлено: {e}")
    finally:
        env.close()

    if rewards:
        print(f"\n{'='*50}")
        print(f"Итого за {len(rewards)} эпизодов:")
        print(f"  Средний reward:  {np.mean(rewards):.1f}")
        print(f"  Средний X-pos:   {np.mean(x_positions):.0f}")
        print(f"  Флагов:          {sum(flags)}/{len(rewards)}")
        print(f"{'='*50}")


if __name__ == "__main__":
    main()
