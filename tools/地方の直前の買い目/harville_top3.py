"""1着の確率（単勝オッズの支持の割合）から、3着以内に入る確率を出す。"""

from __future__ import annotations

import numpy as np


class HarvilleTop3:
    """1着の馬を除いた残りの割合で 2着を、さらに除いた残りで 3着を選ぶ、と見る近似。
    人気馬で実際より高く、人気薄で低く出る癖があるので、そのままは使わず ``MarketScale`` で実際に来た率に合わせ直す。"""

    def of(self, share: np.ndarray) -> np.ndarray:
        """``share`` は1レースぶんの 1着の確率（合計 1）。同じ並びで、3着以内の確率を返す。"""
        share = np.asarray(share, dtype=float)
        rest = 1.0 - share
        first = np.divide(share, rest, out=np.zeros_like(share), where=rest > 0)
        second = share * (first.sum() - first)
        rest_of_two = rest[:, None] - share[None, :]
        pairs = np.divide(first[:, None] * share[None, :], rest_of_two, out=np.zeros_like(rest_of_two), where=rest_of_two > 0)
        np.fill_diagonal(pairs, 0.0)
        third = share * (pairs.sum() - pairs.sum(axis=0) - pairs.sum(axis=1))
        return np.minimum(share + second + third, 1.0)
