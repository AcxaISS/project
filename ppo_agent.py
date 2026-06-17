"""
ppo_agent.py — PPO агент с CNN-политикой
CNN архитектура: 3 свёрточных слоя → LSTM (опционально) → Actor + Critic heads
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical


# ── CNN-сеть (общий энкодер для Actor и Critic) ───────────────────────────

class MarioCNN(nn.Module):
    """
    Входные данные: (B, 4, 84, 84)  — 4 стакованных grayscale кадра
    Архитектура похожа на DeepMind Atari CNN (Nature DQN).
    """

    def __init__(self, in_channels=4):
        super().__init__()
        self.conv = nn.Sequential(
            # (B, 4, 84, 84) → (B, 32, 20, 20)
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            # → (B, 64, 9, 9)
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            # → (B, 64, 7, 7)
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )
        self.out_dim = 64 * 7 * 7  # 3136

    def forward(self, x):
        # x: (B, 4, 84, 84), уже нормализованный в [0,1]
        return self.conv(x).flatten(start_dim=1)


# ── Actor-Critic политика ─────────────────────────────────────────────────

class MarioActorCritic(nn.Module):
    """
    Раздельные головы Actor (политика) и Critic (оценка стоимости).
    Общий CNN энкодер с независимыми MLP.
    """

    def __init__(self, obs_shape, n_actions):
        super().__init__()
        in_channels = obs_shape[0]  # 4

        # Общий CNN
        self.encoder = MarioCNN(in_channels)
        enc_dim = self.encoder.out_dim  # 3136

        # Actor head
        self.actor = nn.Sequential(
            nn.Linear(enc_dim, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions),
        )

        # Critic head
        self.critic = nn.Sequential(
            nn.Linear(enc_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 1),
        )

        # Инициализация весов
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Меньший gain для выходного слоя актора
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)

    def forward(self, obs):
        """Возвращает (logits, value)."""
        feat   = self.encoder(obs)
        logits = self.actor(feat)
        value  = self.critic(feat).squeeze(-1)
        return logits, value

    def get_action_and_value(self, obs):
        logits, value = self.forward(obs)
        dist    = Categorical(logits=logits)
        action  = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob, value

    def evaluate_actions(self, obs, actions):
        logits, value = self.forward(obs)
        dist     = Categorical(logits=logits)
        log_prob = dist.log_prob(actions)
        entropy  = dist.entropy()
        return log_prob, entropy, value

    def get_value(self, obs):
        _, value = self.forward(obs)
        return value


# ── PPO агент ─────────────────────────────────────────────────────────────

class PPOAgent:
    def __init__(
        self,
        obs_shape,
        n_actions,
        lr=2.5e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.2,
        n_epochs=4,
        batch_size=256,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        device="cpu",
    ):
        self.gamma       = gamma
        self.gae_lambda  = gae_lambda
        self.clip_eps    = clip_eps
        self.n_epochs    = n_epochs
        self.batch_size  = batch_size
        self.ent_coef    = ent_coef
        self.vf_coef     = vf_coef
        self.max_grad_norm = max_grad_norm
        self.device      = torch.device(device)

        self.policy = MarioActorCritic(obs_shape, n_actions).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr, eps=1e-5)

        # Learning rate scheduler (линейный спад)
        self._lr_init = lr
        self._update_count = 0

    # ── Публичные методы ──────────────────────────────────────────────────

    def get_action_and_value(self, obs_tensor):
        return self.policy.get_action_and_value(obs_tensor)

    def get_value(self, obs_tensor):
        return self.policy.get_value(obs_tensor)

    def update(self, obs_buf, act_buf, rew_buf, done_buf, logp_buf, val_buf, next_val):
        """
        Основной шаг обновления PPO.
        Все буферы имеют форму (T, n_envs, ...).
        """
        T, n_envs = rew_buf.shape

        # ── GAE (Generalized Advantage Estimation) ────────────────────────
        advantages = self._compute_gae(rew_buf, val_buf, done_buf, next_val)
        returns    = advantages + val_buf

        # Flatten: (T*n_envs,)
        b_obs        = torch.FloatTensor(obs_buf.reshape(-1, *obs_buf.shape[2:])).to(self.device)
        b_actions    = torch.LongTensor(act_buf.reshape(-1)).to(self.device)
        b_logprobs   = torch.FloatTensor(logp_buf.reshape(-1)).to(self.device)
        b_returns    = torch.FloatTensor(returns.reshape(-1)).to(self.device)
        b_advantages = torch.FloatTensor(advantages.reshape(-1)).to(self.device)

        # Нормализация преимуществ
        b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

        # ── Mini-batch обновления ─────────────────────────────────────────
        n_samples = T * n_envs
        indices   = np.arange(n_samples)

        metrics = {
            "policy_loss": [],
            "value_loss":  [],
            "entropy":     [],
            "approx_kl":   [],
            "clip_frac":   [],
        }

        for _ in range(self.n_epochs):
            np.random.shuffle(indices)
            for start in range(0, n_samples, self.batch_size):
                end = start + self.batch_size
                mb_idx = indices[start:end]

                mb_obs    = b_obs[mb_idx]
                mb_acts   = b_actions[mb_idx]
                mb_logp   = b_logprobs[mb_idx]
                mb_ret    = b_returns[mb_idx]
                mb_adv    = b_advantages[mb_idx]

                new_logp, entropy, new_val = self.policy.evaluate_actions(mb_obs, mb_acts)

                # Отношение вероятностей
                log_ratio  = new_logp - mb_logp
                ratio      = log_ratio.exp()

                # Approx KL
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean().item()
                    clip_frac = ((ratio - 1.0).abs() > self.clip_eps).float().mean().item()

                # Policy loss (PPO-Clip)
                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * ratio.clamp(1 - self.clip_eps, 1 + self.clip_eps)
                pg_loss  = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss (clipped)
                v_loss = 0.5 * ((new_val - mb_ret) ** 2).mean()

                # Энтропийный бонус
                entropy_loss = entropy.mean()

                # Суммарный loss
                loss = pg_loss + self.vf_coef * v_loss - self.ent_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                metrics["policy_loss"].append(pg_loss.item())
                metrics["value_loss"].append(v_loss.item())
                metrics["entropy"].append(entropy_loss.item())
                metrics["approx_kl"].append(approx_kl)
                metrics["clip_frac"].append(clip_frac)

        self._update_count += 1

        return {k: float(np.mean(v)) for k, v in metrics.items()}

    # ── Приватные методы ──────────────────────────────────────────────────

    def _compute_gae(self, rewards, values, dones, next_values):
        """Вычисляет GAE-лямбда преимущества."""
        T, n_envs = rewards.shape
        advantages = np.zeros_like(rewards)
        last_gae   = np.zeros(n_envs)

        for t in reversed(range(T)):
            if t == T - 1:
                next_non_terminal = 1.0 - dones[t]
                next_val = next_values
            else:
                next_non_terminal = 1.0 - dones[t]
                next_val = values[t + 1]

            delta      = rewards[t] + self.gamma * next_val * next_non_terminal - values[t]
            last_gae   = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae

        return advantages

    def state_dict(self):
        return {
            "policy": self.policy.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "update_count": self._update_count,
        }

    def load_state_dict(self, sd):
        self.policy.load_state_dict(sd["policy"])
        self.optimizer.load_state_dict(sd["optimizer"])
        self._update_count = sd.get("update_count", 0)
