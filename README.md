# 🍄 Super Mario Bros NES — PPO + CNN Speedrun Bot

Бот для скоростного прохождения Super Mario Bros на NES.  
Алгоритм: **Proximal Policy Optimization (PPO)** + **CNN политика** (DeepMind Atari-style).

---

## Архитектура

```
Входной кадр (84×84 grayscale × 4 стека)
          │
    ┌─────▼──────────────────────────┐
    │  CNN Encoder (shared weights)  │
    │  Conv(8×8, s4) → ReLU  32 ch  │
    │  Conv(4×4, s2) → ReLU  64 ch  │
    │  Conv(3×3, s1) → ReLU  64 ch  │
    │  Flatten → 3136               │
    └──────┬──────────────┬──────────┘
           │              │
    ┌──────▼──────┐ ┌─────▼───────┐
    │    Actor    │ │   Critic    │
    │ Linear(512) │ │ Linear(512) │
    │ ReLU        │ │ ReLU        │
    │ Linear(9)   │ │ Linear(1)   │
    │  (logits)   │ │  (value V)  │
    └──────┬──────┘ └─────┬───────┘
           │              │
        Действие       Оценка V(s)
```

---

## Действия (9 штук)

| # | Кнопки          | Описание              |
|---|-----------------|------------------------|
| 0 | —               | Стоять                |
| 1 | RIGHT           | Вправо                |
| 2 | LEFT            | Влево                 |
| 3 | RIGHT + A       | Вправо + прыжок       |
| 4 | LEFT  + A       | Влево  + прыжок       |
| 5 | RIGHT + B       | Вправо + бег          |
| 6 | RIGHT + A + B   | Вправо + прыжок + бег ← спидран-мув |
| 7 | A               | Прыжок на месте       |
| 8 | B               | Бег на месте          |

---

## Препроцессинг кадра

1. RGB → Grayscale
2. Resize 240×256 → 84×84
3. Stack 4 последних кадра → тензор (4, 84, 84)
4. Нормализация [0, 255] → [0, 1]
5. Skip frames: каждое действие повторяется 4 кадра

---

## Reward Shaping

- **+dx** — продвижение вправо (встроенно в gym-super-mario-bros)
- **+15** — взятие флага (финиш уровня)
- **+time/40** — бонус за оставшееся время
- **−15** — смерть (потеря жизни)
- **−0.01/шаг** — штраф за стояние на месте
- Клиппинг: reward ∈ [−1, 1]

---

## Установка

```bash
# 1. Клонируйте / скопируйте проект
cd mario_ppo

# 2. Установите зависимости
pip install -r requirements.txt

# 3. Убедитесь что gym-super-mario-bros работает
python -c "import gym_super_mario_bros; print('OK')"
```

> **GPU**: рекомендуется NVIDIA с CUDA. Установите PyTorch с CUDA:  
> `pip install torch --index-url https://download.pytorch.org/whl/cu121`

---

## Запуск обучения

```bash
# Базовый запуск (World 1-1, 8 параллельных сред)
python train.py

# Кастомные параметры
python train.py \
    --world 1 --stage 1 \
    --n_envs 8 \
    --total_steps 10000000 \
    --lr 2.5e-4 \
    --rollout_steps 512 \
    --batch_size 256

# Продолжить с чекпоинта
python train.py --checkpoint checkpoints/best.pt

# С рендером (медленнее)
python train.py --render --n_envs 1
```

---

## Оценка обученного агента

```bash
# Запуск 5 эпизодов
python evaluate.py --checkpoint checkpoints/best.pt --render

# Детерминированный режим (argmax)
python evaluate.py --checkpoint checkpoints/best.pt --deterministic --episodes 10
```

---

## Гиперпараметры PPO

| Параметр       | Значение | Описание                          |
|----------------|----------|-----------------------------------|
| γ (gamma)      | 0.99     | Дисконт будущих наград            |
| λ (GAE)        | 0.95     | GAE параметр                      |
| ε (clip)       | 0.2      | Клиппинг PPO                      |
| lr             | 2.5e-4   | Learning rate (Adam)              |
| n_epochs       | 4        | Эпох на каждый роллаут            |
| batch_size     | 256      | Размер мини-батча                 |
| rollout_steps  | 512      | Шагов на env до обновления        |
| n_envs         | 8        | Параллельных сред                 |
| ent_coef       | 0.01     | Коэффициент энтропийного бонуса   |
| vf_coef        | 0.5      | Коэффициент value loss            |
| grad_clip      | 0.5      | Клиппинг градиентов               |

---

## Структура проекта

```
mario_ppo/
├── train.py         # Главный цикл обучения
├── ppo_agent.py     # PPO агент + CNN политика
├── env_wrapper.py   # Обёртки среды (actions, reward, preprocessing)
├── evaluate.py      # Запуск и оценка агента
├── utils.py         # Логгер, чекпоинты
├── requirements.txt
└── README.md
```

---

## Советы по обучению

- **~2M шагов**: агент начинает стабильно бежать вправо
- **~5M шагов**: первые прохождения уровня
- **~10M шагов**: стабильное прохождение 1-1
- Для сложных уровней (8-x) нужно **50M+** шагов

### Для ускорения:
- Увеличьте `--n_envs 16` (если хватает RAM)
- Используйте GPU (10-20× быстрее)
- `--batch_size 512` при большом `n_envs`
