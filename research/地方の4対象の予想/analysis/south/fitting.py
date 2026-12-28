"""レースの中の当たり（勝ち馬・当たった組）をじかに当てる、足し算の式の重みを決める部品。"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

import a21_softmax


def fit_weights(x: np.ndarray, offset: np.ndarray, starts: np.ndarray, won: np.ndarray, ridge: float = 5.0) -> np.ndarray:
    """確率 = レースの中の softmax(offset ＋ x・重み)。``won`` は当たりが 1 の列、``starts`` は各レースの最初の行。"""
    def loss(w: np.ndarray) -> tuple[float, np.ndarray]:
        p = a21_softmax.group_softmax(offset + x @ w, starts)
        return -np.log(np.clip(p[won > 0], 1e-12, None)).sum() + ridge * (w ** 2).sum(), x.T @ (p - won) + 2 * ridge * w

    return minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B").x
