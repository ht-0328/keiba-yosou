"""着順（1〜3着の馬番）から、券種ごとの当たりの組を作る部品（着順を何度も作り直す見積もりで使う）。"""

from __future__ import annotations

import numpy as np


def winners(finish: np.ndarray, ticket: str, heads: int) -> list[np.ndarray]:
    """1〜3着の馬番（回数 × 3）→ 当たる組の番号（1つか、複数当たる券種は複数）。"""
    i, j, k = finish.T
    pair = lambda x, y: np.minimum(x, y) * 10000 + np.maximum(x, y) * 100
    trio = np.sort(finish, axis=1)
    return {"単勝": [i * 10000], "複勝": [i * 10000, j * 10000, *([k * 10000] if heads >= 8 else [])], "馬連": [pair(i, j)], "馬単": [i * 10000 + j * 100], "ワイド": [pair(i, j), pair(i, k), pair(j, k)],
            "3連複": [trio[:, 0] * 10000 + trio[:, 1] * 100 + trio[:, 2]], "3連単": [i * 10000 + j * 100 + k]}[ticket]
