"""1レースの勝つ確率から、組（馬単・馬連・ワイド・3連複・3連単）の確率を作る部品。

着順の依存関係: 1着が決まったあとの2着は、残りの馬の「勝つ確率の λ2 乗」の割合で、3着は「λ3 乗」の割合で決まると置く
（λ = 1 が素直な割り振り。人気馬は 2・3 着では勝つ確率の比ほど強くないので、ふつう λ は 1 より小さい）。λ は過去のレースで決める。
"""

from __future__ import annotations

import numpy as np


def order_probabilities(p: np.ndarray, lambda2: float = 1.0, lambda3: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """勝つ確率 ``p``（合計 1）から、(1着 i・2着 j) の表と (1着 i・2着 j・3着 k) の表を返す。対角（同じ馬）は 0。"""
    n = len(p)
    q2 = p ** lambda2
    q2 = q2 / q2.sum()
    q3 = p ** lambda3
    q3 = q3 / q3.sum()
    eye = np.eye(n, dtype=bool)
    second = q2[None, :] / np.clip(1.0 - q2[:, None], 1e-12, None)          # second[i, j] = i が勝ったときの j の2着
    second[eye] = 0.0
    exacta = p[:, None] * second
    rest = np.clip(1.0 - q3[:, None] - q3[None, :], 1e-12, None)            # rest[i, j] = i・j を除いた残りの重み
    third = q3[None, None, :] / rest[:, :, None]
    trifecta = exacta[:, :, None] * third
    index = np.arange(n)
    trifecta[index, index, :] = 0.0
    trifecta[index, :, index] = 0.0
    trifecta[:, index, index] = 0.0
    return exacta, trifecta


def quinella(exacta: np.ndarray) -> np.ndarray:
    """馬連（i・j が 1・2 着。順不同）。上三角だけ使う。"""
    return exacta + exacta.T


def trio(trifecta: np.ndarray) -> np.ndarray:
    """3連複（i・j・k が 1〜3 着。順不同）。どの並びの添字でも同じ値。"""
    return (trifecta + trifecta.transpose(0, 2, 1) + trifecta.transpose(1, 0, 2) + trifecta.transpose(1, 2, 0)
            + trifecta.transpose(2, 0, 1) + trifecta.transpose(2, 1, 0))


def wide(trio_table: np.ndarray) -> np.ndarray:
    """ワイド（i・j がともに 3 着以内。順不同）。3連複の表を、3頭目について足す（同じ3頭を2回数えない）。"""
    return trio_table.sum(axis=2)


def place(trifecta: np.ndarray) -> np.ndarray:
    """3着以内に入る確率（馬ごと）。"""
    return trifecta.sum(axis=(1, 2)) + trifecta.sum(axis=(0, 2)) + trifecta.sum(axis=(0, 1))


def top2(exacta: np.ndarray) -> np.ndarray:
    """2着以内に入る確率（馬ごと）。"""
    return exacta.sum(axis=1) + exacta.sum(axis=0)


def order_log_likelihood(p: np.ndarray, first: int, second: int, third: int | None, lambda2: float, lambda3: float) -> tuple[float, float]:
    """実際の 1〜3 着（添字）に付けた、2着の条件付き確率の対数と、3着の条件付き確率の対数。λ を決めるのに使う。"""
    q2 = p ** lambda2
    q2 = q2 / q2.sum()
    log_second = float(np.log(max(q2[second] / max(1.0 - q2[first], 1e-12), 1e-12)))
    if third is None:
        return log_second, 0.0
    q3 = p ** lambda3
    q3 = q3 / q3.sum()
    log_third = float(np.log(max(q3[third] / max(1.0 - q3[first] - q3[second], 1e-12), 1e-12)))
    return log_second, log_third


def position_tables(win: np.ndarray, second: np.ndarray, third: np.ndarray, rounds: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """馬ごとの「1着・ちょうど2着・ちょうど3着」の確率（どれも合計 1）に合う、(1着 i・2着 j) の表と (1着 i・2着 j・3着 k) の表。

    勝ち切る馬と 2〜3 着に来る馬を、馬ごとに分けて持てる（勝つ確率の比だけから 2・3 着を割り振らない）。
    「同じ馬が2つの着順を取らない」という決まりの中で、行の合計（1着）と列の合計（2着・3着）が合うまで、交互に割り直す。
    """
    n = len(win)
    off = ~np.eye(n, dtype=bool)
    exacta = np.outer(win, second) * off
    for _ in range(rounds):
        exacta *= (second / np.clip(exacta.sum(axis=0), 1e-12, None))[None, :]
        exacta *= (win / np.clip(exacta.sum(axis=1), 1e-12, None))[:, None]
    if n < 3:
        return exacta, np.zeros((n, n, n))
    distinct = off[:, :, None] & off[:, None, :] & off[None, :, :]
    trifecta = exacta[:, :, None] * third[None, None, :] * distinct
    for _ in range(rounds):
        trifecta *= (third / np.clip(trifecta.sum(axis=(0, 1)), 1e-12, None))[None, None, :]
        trifecta *= (exacta / np.clip(trifecta.sum(axis=2), 1e-12, None))[:, :, None]
    return exacta, trifecta
