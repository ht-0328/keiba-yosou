"""1レースの「1着・2着・3着の組の確率」から、9券種の当たる確率を作る（本番の買い目づくりとバックテストが、同じこの部品を使う）。

- もとになるのは 3 連単の表 ``order[i, j, k]``（馬 i が1着・j が2着・k が3着。合計 1）。馬の並びは渡した ``numbers`` の順。
- 枠連・枠単は、馬ごとの1・2着の組の確率を枠で足す。同じ枠に2頭以上いるときも、どの着順の組も1回だけ数える。
  ゾロ目（同じ枠どうし）は、その枠の別々の2頭が1・2着になる確率。1頭しかいない枠のゾロ目は 0 になり、候補に出ない。
- 複勝とワイドの対象は、発売のときの頭数で決まる（複勝は 7 頭以下なら2着まで。ワイドは頭数によらず3着まで）。
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

import base

PLACE_THREE_FROM = 8          # 複勝の対象が3着までになる頭数
PLACE_SOLD_FROM = 5           # 複勝を売る頭数の下限


def order_table(win: Sequence[float], second_power: float = 1.0, third_power: float = 1.0) -> np.ndarray:
    """勝つ確率から3連単の表を作る。2着は残りの馬の「勝つ確率の ``second_power`` 乗」の割合、3着は「``third_power`` 乗」の割合で決まると見る。"""
    import combo

    p = np.clip(np.asarray(win, dtype=float), 1e-9, None)
    return combo.order_probabilities(p / p.sum(), second_power, third_power)[1]


def frame_pairs(exacta: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """(1着の馬・2着の馬) の表を、(1着の枠・2着の枠) の表（8 × 8）に足し合わせる。"""
    member = (np.asarray(frames)[:, None] == np.arange(1, 9)[None, :]).astype(float)
    return member.T @ exacta @ member


def probabilities(order: np.ndarray, numbers: Sequence[int], frames: Sequence[int], sold: Sequence[str] = base.TICKETS, runners: int | None = None) -> pd.DataFrame:
    """当たる確率の表（ticket・a・b・c・p）。``sold`` に無い券種は出さない。``runners`` は複勝の対象を決める発売のときの頭数（省けば馬の数）。"""
    numbers, frames = np.asarray(numbers, dtype=int), np.asarray(frames, dtype=int)
    count, field = len(numbers), runners or len(numbers)
    exacta = order.sum(axis=2)
    win, second, third = exacta.sum(axis=1), exacta.sum(axis=0), order.sum(axis=(0, 1))
    parts = []

    def add(ticket: str, columns: list[np.ndarray], p: np.ndarray) -> None:
        if ticket in sold:
            filled = [*columns, *[np.zeros(len(p), dtype=int)] * (3 - len(columns))]
            parts.append(pd.DataFrame({"ticket": ticket, "a": filled[0], "b": filled[1], "c": filled[2], "p": p}))

    add("単勝", [numbers], win)
    if field >= PLACE_SOLD_FROM:
        add("複勝", [numbers], win + second + (third if field >= PLACE_THREE_FROM else 0.0))
    first, last = np.nonzero(~np.eye(count, dtype=bool))
    add("馬単", [numbers[first], numbers[last]], exacta[first, last])
    small, large = _ascending(numbers, 2)
    add("馬連", [numbers[small], numbers[large]], (exacta + exacta.T)[small, large])
    trio = sum(np.transpose(order, axes) for axes in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)))
    add("ワイド", [numbers[small], numbers[large]], trio.sum(axis=2)[small, large])
    one, two, three = _ascending(numbers, 3)
    add("3連複", [numbers[one], numbers[two], numbers[three]], trio[one, two, three])
    index = np.arange(count)
    i, j, k = np.nonzero((index[:, None, None] != index[None, :, None]) & (index[:, None, None] != index[None, None, :]) & (index[None, :, None] != index[None, None, :]))
    add("3連単", [numbers[i], numbers[j], numbers[k]], order[i, j, k])
    pairs = frame_pairs(exacta, frames)
    size = np.bincount(frames, minlength=9)[1:]
    row, column = np.nonzero((size[:, None] > 0) & (size[None, :] > 0) & ((size >= 2)[:, None] | ~np.eye(8, dtype=bool)))
    add("枠単", [row + 1, column + 1], pairs[row, column])
    keep = row <= column
    row, column = row[keep], column[keep]
    add("枠連", [row + 1, column + 1], np.where(row == column, pairs[row, column], pairs[row, column] + pairs[column, row]))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["ticket", "a", "b", "c", "p"])


def _ascending(numbers: np.ndarray, size: int) -> tuple[np.ndarray, ...]:
    """番号の小さい順に並ぶ組の、馬の位置。"""
    if size == 2:
        return np.nonzero(numbers[:, None] < numbers[None, :])
    return np.nonzero((numbers[:, None, None] < numbers[None, :, None]) & (numbers[None, :, None] < numbers[None, None, :]))
