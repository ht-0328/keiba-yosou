"""1着の確率から、Harville の式で各馬の3着以内の確率を出す。"""

from __future__ import annotations

import numpy as np

_FLOOR = 1e-9


def harville_top3(win: np.ndarray) -> np.ndarray:
    """``win``（1レースの各馬の1着の確率。合計 1）から、各馬が3着以内に入る確率。

    Harville の式: 1着が決まったあとの2着は、残りの馬の1着の確率の比で決まる、と置く。
    例: 1着の確率が 0.5・0.3・0.2 の3頭なら、3頭とも 1.0。
    """
    win = np.asarray(win, dtype=np.float64)
    first = win
    # second[i] = Σ_{j≠i} p_j × p_i ÷ (1 − p_j)
    share = win / np.maximum(1.0 - win, _FLOOR)
    second = win * (share.sum() - share)
    # third[i] = Σ_{j≠i} Σ_{k≠i,j} p_j × p_k ÷ (1 − p_j) × p_i ÷ (1 − p_j − p_k)
    pair = win[:, None] * win[None, :] / np.maximum(1.0 - win[:, None], _FLOOR)
    rest = np.maximum(1.0 - win[:, None] - win[None, :], _FLOOR)
    weight = pair / rest
    np.fill_diagonal(weight, 0.0)
    total = weight.sum()
    involved = weight.sum(axis=0) + weight.sum(axis=1)
    third = win * (total - involved)
    return np.clip(first + second + third, 0.0, 1.0)
