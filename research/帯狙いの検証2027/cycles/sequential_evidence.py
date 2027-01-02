"""いつ見てもよい数え方: 新しい形が基準より当たると言えるだけの差がたまったかを、レースごとの小さな賭けで積み上げる。

レースごとの差 x = log(新しい形が当たりに付けた確率 ÷ 基準が当たりに付けた確率)。「新しい形は基準より良くない」（前の日までに何が
起きていても、次のレースの x の平均は 0 以下）が正しいなら、元手 1 から「元手 ← 元手 × (1 + λx)」を続けても、元手は平均で増えない。
だから、どの時点で見ても、元手が一度でも 1 ÷ α 倍を超える確率は α 以下になる（Ville の不等式）。途中で何度見ても、超えたところで止めてもよい。

λ は前の開催日までの x だけで決める（その日のレースの結果は使わない）。1レースで失うのは元手の半分までにする。
"""

from __future__ import annotations

import numpy as np

#: 1レースで失ってよい元手の割合の上限。
_MOST_LOSS = 0.5
#: 始めの見込みが無いときの値（レースの数・x の平均・x² の平均）。最初の開催日は賭けない。
NO_START = (0.0, 0.0, 0.0)


def worst_gaps(gaps: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """レースごとの、起こりうる最悪の x。``gaps`` は組（馬）ごとの log(新しい形の確率 ÷ 基準の確率)、``starts`` はレースごとの最初の行。

    レースの前に決まる値なので、λ を抑えるのに使ってよい。
    """
    return np.minimum.reduceat(gaps, starts)


def start_from(gaps: np.ndarray) -> tuple[float, float, float]:
    """前の期間の x から作る始めの見込み（レースの数・x の平均・x² の平均）。"""
    return (float(len(gaps)), float(np.mean(gaps)), float(np.mean(gaps**2))) if len(gaps) else NO_START


def stake_rates(gaps: np.ndarray, worst: np.ndarray, days: np.ndarray, start: tuple[float, float, float] = NO_START) -> np.ndarray:
    """レースごとの λ = それまでの x の平均 ÷ x² の平均（元手がいちばん速く増える割合の見積もり）。

    「それまで」は ``start``（前の期間の見込み）と、その期間の前の開催日まで。平均が負なら賭けない（0）。
    最悪の x が出ても元手の半分までしか失わない大きさに抑える。
    """
    unique, at = np.unique(days, return_inverse=True)
    sums = np.zeros((len(unique), 2))
    np.add.at(sums, at, np.column_stack([gaps, gaps**2]))
    before = np.vstack([np.zeros(2), np.cumsum(sums, axis=0)[:-1]])[at]          # 前の開催日までの合計（その日の分は入れない）
    races, mean, square = start
    rate = (races * mean + before[:, 0]) / np.maximum(races * square + before[:, 1], 1e-12)
    return np.clip(rate, 0.0, _MOST_LOSS / np.maximum(-worst, 1e-12))


def evidence_logs(gaps: np.ndarray, rates: np.ndarray) -> np.ndarray:
    """走った順に積んだ、元手の対数（レースごと。行は走った順に並んでいること）。"""
    return np.cumsum(np.log1p(rates * gaps), axis=-1)


def crossing(logs: np.ndarray, line: float) -> int | None:
    """元手が初めて ``line`` 倍に届いたレースの番号（0 から）。届かなければ ``None``。"""
    over = np.flatnonzero(logs >= np.log(line))
    return int(over[0]) if len(over) else None
