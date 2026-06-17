"""
env_wrapper.py — обёртка над gym-super-mario-bros
Все обёртки написаны через gym.Wrapper (не ObservationWrapper/RewardWrapper)
для совместимости с любой версией gym.
"""

import numpy as np
import gym
from gym import spaces
from collections import deque
import cv2

try:
    import gym_super_mario_bros
    from nes_py.wrappers import JoypadSpace
    NES_AVAILABLE = True
except ImportError:
    NES_AVAILABLE = False
    print("ВНИМАНИЕ: gym-super-mario-bros не установлен. Используется заглушка.")


# ── Совместимый reset/step ──────────────────────────────────────────────────

def _safe_reset(env):
    """gym < 0.26 → obs,  gym >= 0.26 → (obs, info). Всегда возвращает obs."""
    result = env.reset()
    return result[0] if isinstance(result, tuple) else result


def _safe_step(env, action):
    """gym < 0.26 → (obs,r,done,info),  gym >= 0.26 → (obs,r,term,trunc,info)."""
    result = env.step(action)
    if len(result) == 5:
        obs, reward, terminated, truncated, info = result
        return obs, reward, bool(terminated or truncated), info
    return result


# ── Кастомные действия ──────────────────────────────────────────────────────

SPEEDRUN_ACTIONS = [
    [],                   # 0: стоять
    ["right"],            # 1: вправо
    ["left"],             # 2: влево
    ["right", "A"],       # 3: вправо + прыжок
    ["left",  "A"],       # 4: влево  + прыжок
    ["right", "B"],       # 5: вправо + бег
    ["right", "A", "B"],  # 6: вправо + прыжок + бег  ← спидран
    ["A"],                # 7: прыжок на месте
    ["B"],                # 8: бег на месте
]


# ── Заглушка без ROM ────────────────────────────────────────────────────────

class MockMarioEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.observation_space = spaces.Box(0, 255, (240, 256, 3), dtype=np.uint8)
        self.action_space = spaces.Discrete(len(SPEEDRUN_ACTIONS))
        self._x_pos = 0
        self._step  = 0

    def reset(self, **kwargs):
        self._x_pos = 0
        self._step  = 0
        return np.zeros((240, 256, 3), dtype=np.uint8)

    def step(self, action):
        self._step += 1
        dx = 3 if action in (1, 3, 5, 6) else -1 if action in (2, 4) else 0
        self._x_pos = max(0, self._x_pos + dx)
        reward = dx * 0.1
        done   = self._step >= 1000 or self._x_pos >= 3000
        info   = {"x_pos": self._x_pos, "flag_get": self._x_pos >= 3000,
                  "time": max(0, 400 - self._step), "life": 2}
        obs = np.random.randint(0, 255, (240, 256, 3), dtype=np.uint8)
        return obs, reward, done, info

    def render(self, mode="rgb_array"):
        return np.zeros((240, 256, 3), dtype=np.uint8)


# ── Обёртки (все через gym.Wrapper напрямую) ────────────────────────────────

class SkipFrame(gym.Wrapper):
    """Повторяет действие skip раз, суммирует reward."""

    def __init__(self, env, skip=4):
        super().__init__(env)
        self._skip = skip

    def reset(self, **kwargs):
        return _safe_reset(self.env)

    def step(self, action):
        total_reward = 0.0
        done = False
        info = {}
        obs  = None
        for _ in range(self._skip):
            obs, reward, done, info = _safe_step(self.env, action)
            total_reward += reward
            if done:
                break
        return obs, total_reward, done, info


class GrayScaleObservation(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        h, w = env.observation_space.shape[:2]
        self.observation_space = spaces.Box(0, 255, (h, w, 1), dtype=np.uint8)

    def reset(self, **kwargs):
        return self._gray(_safe_reset(self.env))

    def step(self, action):
        obs, reward, done, info = _safe_step(self.env, action)
        return self._gray(obs), reward, done, info

    def _gray(self, obs):
        gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        return gray[:, :, np.newaxis]


class ResizeObservation(gym.Wrapper):
    def __init__(self, env, size=84):
        super().__init__(env)
        self.size = size
        self.observation_space = spaces.Box(0, 255, (size, size, 1), dtype=np.uint8)

    def reset(self, **kwargs):
        return self._resize(_safe_reset(self.env))

    def step(self, action):
        obs, reward, done, info = _safe_step(self.env, action)
        return self._resize(obs), reward, done, info

    def _resize(self, obs):
        r = cv2.resize(obs[:, :, 0], (self.size, self.size), interpolation=cv2.INTER_AREA)
        return r[:, :, np.newaxis]


class FrameStack(gym.Wrapper):
    """Стакает N кадров → (N, H, W), нормализованных в [0, 1]."""

    def __init__(self, env, n=4):
        super().__init__(env)
        self.n = n
        h, w = env.observation_space.shape[:2]
        self.observation_space = spaces.Box(0, 1, (n, h, w), dtype=np.float32)
        self._frames = deque(maxlen=n)

    def reset(self, **kwargs):
        obs = _safe_reset(self.env)
        for _ in range(self.n):
            self._frames.append(obs[:, :, 0])
        return self._stacked()

    def step(self, action):
        obs, reward, done, info = _safe_step(self.env, action)
        self._frames.append(obs[:, :, 0])
        return self._stacked(), reward, done, info

    def _stacked(self):
        return np.stack(list(self._frames), axis=0).astype(np.float32) / 255.0


class SpeedrunReward(gym.Wrapper):
    """Reward shaping для спидрана."""

    def __init__(self, env):
        super().__init__(env)
        self._prev_x    = 0
        self._prev_life = 2

    def reset(self, **kwargs):
        obs = _safe_reset(self.env)
        self._prev_x    = 0
        self._prev_life = 2
        return obs

    def step(self, action):
        obs, reward, done, info = _safe_step(self.env, action)

        x_pos = info.get("x_pos",   self._prev_x)
        life  = info.get("life",    self._prev_life)
        flag  = info.get("flag_get", False)
        time_ = info.get("time",    400)

        if life < self._prev_life:
            reward -= 15.0
        if flag:
            reward += 15.0 + time_ / 40.0
        if not flag and x_pos <= self._prev_x + 1:
            reward -= 0.01

        self._prev_x    = x_pos
        self._prev_life = life
        return obs, reward, done, info


class ClipReward(gym.Wrapper):
    """Клиппирует reward в [−1, 1]."""

    def reset(self, **kwargs):
        return _safe_reset(self.env)

    def step(self, action):
        obs, reward, done, info = _safe_step(self.env, action)
        return obs, float(np.clip(reward, -1.0, 1.0)), done, info


# ── Векторизованная среда ───────────────────────────────────────────────────

class VecEnv:
    """Синхронная векторизация без multiprocessing."""

    def __init__(self, env_fns):
        self.envs = [fn() for fn in env_fns]
        self.observation_space = self.envs[0].observation_space
        self.action_space      = self.envs[0].action_space
        self.n_envs            = len(self.envs)

    def reset(self):
        obs = [_safe_reset(e) for e in self.envs]
        return np.stack(obs, axis=0)

    def step(self, actions):
        results = [_safe_step(e, a) for e, a in zip(self.envs, actions)]
        obs, rews, dones, infos = zip(*results)

        obs_arr  = np.stack(obs, axis=0)
        rew_arr  = np.array(rews,  dtype=np.float32)
        done_arr = np.array(dones, dtype=bool)

        for i, (done, env) in enumerate(zip(done_arr, self.envs)):
            if done:
                obs_arr[i] = _safe_reset(env)

        return obs_arr, rew_arr, done_arr, list(infos)

    def close(self):
        for e in self.envs:
            try:
                e.close()
            except Exception:
                pass


# ── Фабрика ─────────────────────────────────────────────────────────────────

def make_single_env(world=1, stage=1, render=False):
    def _make():
        if NES_AVAILABLE:
            env = gym_super_mario_bros.make(f"SuperMarioBros-{world}-{stage}-v0")
            env = JoypadSpace(env, SPEEDRUN_ACTIONS)
        else:
            env = MockMarioEnv()

        env = SpeedrunReward(env)
        env = SkipFrame(env, skip=4)
        env = GrayScaleObservation(env)
        env = ResizeObservation(env, size=84)
        env = FrameStack(env, n=4)
        env = ClipReward(env)
        return env

    return _make


def make_mario_env(world=1, stage=1, n_envs=8, render=False):
    env_fns = [make_single_env(world, stage, render) for _ in range(n_envs)]
    return VecEnv(env_fns)
