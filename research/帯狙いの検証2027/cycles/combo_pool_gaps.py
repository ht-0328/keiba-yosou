"""3連単の組ごとに、ほかの券種の板が同じ出来事に付けた確率との差（対数）を作る。

同じ出来事 = 3連複の板の「3頭が1〜3着（順は問わない）」、馬連の板の「2頭が1・2着（順は問わない）」、馬単の板の「1着と2着」、単勝の市場の「1着」。
どれも、3連単の板の組を足し合わせると、同じ出来事の確率になる。差 = log（ほかの券種の板が言う確率 ÷ 3連単の板を足し合わせた確率）。
例: 3連単の板で1番が1着の組の合計が 0.20、単勝の市場の1番が 0.25 なら、差は log(0.25 ÷ 0.20) = +0.22（単勝のほうが高く見ている）。
"""

from __future__ import annotations

import numpy as np

#: 馬番の大きさ（1〜18。0 は使わない）。
SIDE = 19


def dense_board(race: np.ndarray, numbers: np.ndarray, value: np.ndarray, race_count: int, ordered: bool = False) -> np.ndarray:
    """組の値を、レース・馬番の番地で引ける形（レースの数, 19, …）に並べる。同じ番地の値は足す。組が無い番地は 0。

    ``numbers`` は（行, 馬の数）の馬番。``ordered`` が偽なら、馬番を小さい順に並べてから置く（順を問わない券種）。
    """
    size = numbers.shape[1]
    return np.bincount(flat_index(race, numbers, ordered), weights=value, minlength=race_count * SIDE**size).reshape((race_count, *[SIDE] * size))


def flat_index(race: np.ndarray, numbers: np.ndarray, ordered: bool = False) -> np.ndarray:
    """（レース, 馬番…）の番地を1つの数にする。"""
    placed = numbers.astype(np.int64) if ordered else np.sort(numbers.astype(np.int64), axis=1)
    index = np.asarray(race, dtype=np.int64)
    for column in placed.T:
        index = index * SIDE + column
    return index


def pool_gaps(race: np.ndarray, numbers: np.ndarray, market: np.ndarray, boards: dict[str, np.ndarray], race_count: int) -> dict[str, np.ndarray]:
    """3連単の組（1行 = 1つの組）ごとの、券種の名前 → 差（対数）。ほかの券種の板に無い組は NaN。

    ``numbers`` は 1〜3着の馬番（行, 3）、``market`` は3連単の市場の確率（レースで合計 1）。``boards`` は券種の名前（3連複・馬連・馬単・単勝）→ ``dense_board`` の形。
    """
    events = {"3連複": (numbers, False), "馬連": (numbers[:, :2], False), "馬単": (numbers[:, :2], True), "単勝": (numbers[:, :1], True)}
    gaps = {}
    for name, board in boards.items():
        event, ordered = events[name]
        index = flat_index(race, event, ordered)
        own = np.bincount(index, weights=market, minlength=board.size)[index]
        other = board.reshape(-1)[index]
        with np.errstate(divide="ignore", invalid="ignore"):
            gaps[name] = np.where((own > 0) & (other > 0), np.log(other / own), np.nan)
    return gaps
