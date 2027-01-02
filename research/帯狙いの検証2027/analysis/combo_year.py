"""1年ぶんの3連単の全部の組（使う列だけ。レースの順に並んだ配列）。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ComboYear:
    """1行 = 1つの組。``rid`` の昇順に並び、``starts[i]:starts[i+1]`` が i 番目のレースの組。

    - ``odds``: 確定オッズ（倍）。``payout``: 当たりの組の払戻（100円あたり。外れは 0）。
    - ``q``: 市場の確率（オッズの逆数をレースで合計 1 にそろえた値）。``hv``: 予想の1着の確率から Harville の式で出した組の確率。
    - ``lr``: 1着の馬の「予想 ÷ 市場」の1着の比 × 2・3着の馬の3着以内の比、の対数。
    - ``h``・``m``・``pop``: 1〜3着に置いた馬の馬番・印の番号（``obi_rules.MARK_CODES``）・人気。形は（行, 3）。
    """

    year: int
    rids: np.ndarray
    starts: np.ndarray
    dates: np.ndarray
    odds: np.ndarray
    payout: np.ndarray
    q: np.ndarray
    hv: np.ndarray
    lr: np.ndarray
    h: np.ndarray
    m: np.ndarray
    pop: np.ndarray

    @property
    def race_count(self) -> int:
        return len(self.rids)

    def race_slice(self, at: int) -> slice:
        return slice(int(self.starts[at]), int(self.starts[at + 1]))

    def race_of_row(self) -> np.ndarray:
        """行ごとの、レースの番号（0 始まり）。"""
        return np.repeat(np.arange(self.race_count), np.diff(self.starts))
