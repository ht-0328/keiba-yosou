"""少ない重みだけの2段目: 市場・独自予想・その間の差を足し合わせる重みを、過去のレースで決める（木は使わない。学べるレースが少ないため）。"""

from __future__ import annotations

import numpy as np

import ability


def fit_choice(x: np.ndarray, label: np.ndarray, starts: np.ndarray, prior: np.ndarray, ridge: float, rounds: int = 30) -> np.ndarray:
    """レースの中から1頭を当てる重み。``prior`` に寄せる強さが ``ridge``（レース数に換算したもの）。"""
    weight, group = prior.copy(), np.repeat(np.arange(len(starts)), np.diff(np.append(starts, len(label))))
    for _ in range(rounds):
        p = ability.softmax(x @ weight, starts)
        mean = np.stack([np.bincount(group, p * x[:, at]) for at in range(x.shape[1])], axis=1)
        gap = x - mean[group]
        slope = gap.T @ (label - p) - ridge * (weight - prior)
        curve = (gap * p[:, None]).T @ gap + ridge * np.eye(len(prior))
        step = np.linalg.solve(curve, slope)
        weight = weight + step
        if np.abs(step).max() < 1e-7:
            break
    return weight


def fit_mean(x: np.ndarray, y: np.ndarray, prior: np.ndarray, ridge: float) -> np.ndarray:
    """二乗の誤差を小さくする重み（``prior`` に寄せる）。"""
    return prior + np.linalg.solve(x.T @ x + ridge * np.eye(len(prior)), x.T @ (y - x @ prior))
