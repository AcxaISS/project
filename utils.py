"""
utils.py — вспомогательные утилиты
"""

import os
import json
import time
import numpy as np
import torch
from datetime import datetime


class NumpyEncoder(json.JSONEncoder):
    """Конвертирует numpy-типы в стандартные Python-типы для JSON."""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


class Logger:
    """Логирует метрики в JSON Lines файл."""

    def __init__(self, log_dir="logs"):
        os.makedirs(log_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(log_dir, f"run_{ts}.jsonl")

    def log(self, metrics: dict):
        metrics["timestamp"] = time.time()
        with open(self.path, "a") as f:
            f.write(json.dumps(metrics, cls=NumpyEncoder) + "\n")


def save_checkpoint(agent, path: str, update: int):
    torch.save({
        "update": update,
        "state_dict": agent.state_dict(),
    }, path)


def load_checkpoint(agent, path: str) -> int:
    ckpt = torch.load(path, map_location="cpu")
    agent.load_state_dict(ckpt["state_dict"])
    return ckpt.get("update", 0)


def explained_variance(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    var_y = np.var(y_true)
    return float("nan") if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y
