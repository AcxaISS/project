"""
Super Mario Bros NES — PPO + CNN Speedrun Bot
Управление: влево, вправо, бег (B), прыжок (A)
"""

import os
import time
import argparse
import numpy as np
import torch

from env_wrapper import make_mario_env
from ppo_agent import PPOAgent
from utils import Logger, save_checkpoint, load_checkpoint


def parse_args():
    p = argparse.ArgumentParser(description="Mario PPO Speedrun Bot")
    p.add_argument("--world", type=int, default=1, help="World (1-8)")
    p.add_argument("--stage", type=int, default=1, help="Stage (1-4)")
    p.add_argument("--n_envs", type=int, default=8, help="Parallel envs")
    p.add_argument("--total_steps", type=int, default=10_000_000)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--clip_eps", type=float, default=0.2)
    p.add_argument("--n_epochs", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--rollout_steps", type=int, default=512)
    p.add_argument("--ent_coef", type=float, default=0.01)
    p.add_argument("--vf_coef", type=float, default=0.5)
    p.add_argument("--max_grad_norm", type=float, default=0.5)
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--save_dir", type=str, default="checkpoints")
    p.add_argument("--log_interval", type=int, default=10)
    p.add_argument("--save_interval", type=int, default=100)
    p.add_argument("--render", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Training on World {args.world}-{args.stage}")

    os.makedirs(args.save_dir, exist_ok=True)
    logger = Logger(log_dir="logs")

    # Создаём параллельные среды
    envs = make_mario_env(
        world=args.world,
        stage=args.stage,
        n_envs=args.n_envs,
        render=args.render,
    )

    n_actions = envs.action_space.n
    obs_shape = envs.observation_space.shape  # (4, 84, 84)
    print(f"Actions: {n_actions}, Obs shape: {obs_shape}")

    agent = PPOAgent(
        obs_shape=obs_shape,
        n_actions=n_actions,
        lr=args.lr,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_eps=args.clip_eps,
        n_epochs=args.n_epochs,
        batch_size=args.batch_size,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        max_grad_norm=args.max_grad_norm,
        device=device,
    )

    start_update = 0
    if args.checkpoint:
        start_update = load_checkpoint(agent, args.checkpoint)
        print(f"Resumed from update {start_update}")

    # Буферы для роллаута
    n_envs = args.n_envs
    T = args.rollout_steps

    obs_buf    = np.zeros((T, n_envs, *obs_shape), dtype=np.float32)
    act_buf    = np.zeros((T, n_envs), dtype=np.int64)
    rew_buf    = np.zeros((T, n_envs), dtype=np.float32)
    done_buf   = np.zeros((T, n_envs), dtype=np.float32)
    logp_buf   = np.zeros((T, n_envs), dtype=np.float32)
    val_buf    = np.zeros((T, n_envs), dtype=np.float32)

    obs = envs.reset()  # (n_envs, 4, 84, 84)
    total_steps_done = start_update * T * n_envs
    n_updates = (args.total_steps - total_steps_done) // (T * n_envs)

    best_reward = -np.inf
    episode_rewards = np.zeros(n_envs)
    episode_lengths = np.zeros(n_envs, dtype=int)
    completed_episodes = []

    print(f"\n{'='*60}")
    print(f"  PPO Mario Speedrun Bot — начало обучения")
    print(f"  Обновлений: {n_updates}  |  Шагов на апдейт: {T * n_envs:,}")
    print(f"{'='*60}\n")

    start_time = time.time()

    for update in range(start_update, start_update + n_updates):
        # ---- Сбор роллаута ----
        for t in range(T):
            obs_tensor = torch.FloatTensor(obs).to(device)
            with torch.no_grad():
                actions, log_probs, values = agent.get_action_and_value(obs_tensor)

            actions_np = actions.cpu().numpy()
            next_obs, rewards, dones, infos = envs.step(actions_np)

            obs_buf[t]  = obs
            act_buf[t]  = actions_np
            rew_buf[t]  = rewards
            done_buf[t] = dones.astype(np.float32)
            logp_buf[t] = log_probs.cpu().numpy()
            val_buf[t]  = values.cpu().numpy()

            episode_rewards += rewards
            episode_lengths += 1

            for i, done in enumerate(dones):
                if done:
                    completed_episodes.append({
                        "reward": episode_rewards[i],
                        "length": episode_lengths[i],
                        "x_pos": infos[i].get("x_pos", 0),
                        "flag": infos[i].get("flag_get", False),
                    })
                    episode_rewards[i] = 0
                    episode_lengths[i] = 0

            obs = next_obs

        # Bootstrap value для последнего состояния
        with torch.no_grad():
            next_val = agent.get_value(torch.FloatTensor(obs).to(device)).cpu().numpy()

        # ---- Обновление PPO ----
        metrics = agent.update(
            obs_buf, act_buf, rew_buf, done_buf,
            logp_buf, val_buf, next_val
        )

        total_steps_done += T * n_envs

        # ---- Логирование ----
        if completed_episodes and (update + 1) % args.log_interval == 0:
            recent = completed_episodes[-50:]
            mean_rew = np.mean([e["reward"] for e in recent])
            mean_len = np.mean([e["length"] for e in recent])
            mean_x   = np.mean([e["x_pos"] for e in recent])
            flags     = sum(e["flag"] for e in recent)
            elapsed   = time.time() - start_time
            fps       = total_steps_done / elapsed

            print(
                f"Апдейт {update+1:5d} | "
                f"Steps {total_steps_done/1e6:.2f}M | "
                f"FPS {fps:.0f} | "
                f"Reward {mean_rew:7.1f} | "
                f"X-pos {mean_x:.0f} | "
                f"Флагов {flags}/{len(recent)} | "
                f"PL {metrics['policy_loss']:.4f} | "
                f"VL {metrics['value_loss']:.4f} | "
                f"Ent {metrics['entropy']:.4f}"
            )

            logger.log({
                "update": update + 1,
                "total_steps": total_steps_done,
                "mean_reward": mean_rew,
                "mean_ep_length": mean_len,
                "mean_x_pos": mean_x,
                "flag_completions": flags,
                **metrics,
            })

            if mean_rew > best_reward:
                best_reward = mean_rew
                save_checkpoint(agent, os.path.join(args.save_dir, "best.pt"), update + 1)
                print(f"  ★ Новый рекорд! Reward = {best_reward:.1f}")

        if (update + 1) % args.save_interval == 0:
            save_checkpoint(
                agent,
                os.path.join(args.save_dir, f"checkpoint_{update+1}.pt"),
                update + 1,
            )

    envs.close()
    print("\nОбучение завершено!")


if __name__ == "__main__":
    main()
