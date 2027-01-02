"""発走前の入力で作った組の表（確定の板と払戻つき）と、馬ごとの発走前の値。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..analysis.combo_year import ComboYear


@dataclass(frozen=True)
class DecisionSet:
    """``combos`` は1行 = 1つの組（レースの順）。

    - ``combos.odds``・``combos.q``: **確定の**3連単のオッズと市場の確率（精算と診断にだけ使う）。``combos.payout``: 確定の払戻。
    - ``combos.hv``・``combos.lr``: **発走前の**単勝オッズで作り直した予想から作った Harville の確率と比の対数。``combos.pop``: 発走前の単勝人気。
    - ``board10``: 発走10分前の3連単のオッズ（板の無いレース・板に無い組は NaN）。行は ``combos`` と同じ。
    - ``horse``: 名前 → （レースの数, 19）の表。添字は馬番。``win10``（発走前の単勝オッズ）・``market_win``・``market_top3``（発走前の単勝から見た勝率・3着以内率）・
      ``model_win``・``model_top3``（発走前のオッズで作り直した予想）・``win_final``（確定の単勝オッズ）。いない馬は NaN。
    - ``dropped``: 除いたレースの理由ごとの数。
    """

    combos: ComboYear
    board10: np.ndarray
    horse: dict[str, np.ndarray]
    dropped: dict[str, int]

    def of_horse(self, name: str, place: int) -> np.ndarray:
        """組の ``place``（0=1着・1=2着・2=3着）に置いた馬の、``name`` の値。行は ``combos`` と同じ。"""
        return self.horse[name][self.combos.race_of_row(), self.combos.h[:, place]]

    def has_board(self) -> np.ndarray:
        """レースごとに、発走10分前の3連単の板があるか。"""
        known = np.add.reduceat(np.isfinite(self.board10).astype(np.int64), self.combos.starts[:-1])
        return known > 0
