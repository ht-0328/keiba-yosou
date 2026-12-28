"""買い目の表（1行 = 1点）の、見込みの回収率を数える部品。物差しは informed.py と同じ（締め切りの予想を市場と混ぜた確率 × 確定オッズ）。

形の関数でなく、できあがった買い目から数えるので、オッズの断面が違っても同じ物差しで比べられる。確定オッズは数えるときだけに使う（買い目の入力には使わない）。
"""

from __future__ import annotations

import base
import here  # noqa: F401
import informed
import numpy as np
import pandas as pd
from cases import Case

NAMES = ["a", "b", "c"]


class Hope:
    def __init__(self, table: list[Case]) -> None:
        self._cases = {case.view.race_id: case for case in table}
        self._scale = informed.scale(table)

    def worth(self, race: str, ticket: str, combos: np.ndarray) -> np.ndarray:
        """1円あたりの見込みの払戻。``combos`` は 点 × 馬番（枠連は枠番）。物差しの無い点（材料の無いレースや馬）は NaN。"""
        out, spots = np.full(len(combos), np.nan), self._spots(race, ticket)
        known = np.array([all(int(number) in spots for number in combo) for combo in combos])
        if known.any():
            at = np.array([[spots[int(number)] for number in combo] for combo in combos[known]])
            out[known] = self._scale.of(self._cases[race], ticket)[tuple(at.T)]
        return out

    def _spots(self, race: str, ticket: str) -> dict[int, int]:
        """馬番（枠連は枠番）→ 物差しの表の位置。物差しの無いレースは空。"""
        if race not in self._cases:
            return {}
        numbers = range(1, 9) if ticket == "枠連" else self._cases[race].view.numbers
        return {int(number): at for at, number in enumerate(numbers)}

    def added(self, done: pd.DataFrame) -> pd.DataFrame:
        """精算した買い目に、見込みの払戻（円）の列「見込み」を足す。"""
        parts = []
        for (race, ticket), part in done.groupby(["race_id", "ticket"], sort=False):
            combos = part[NAMES[:base.SIZE[ticket]]].to_numpy()
            parts.append(part.assign(見込み=self.worth(race, ticket, combos) * part["stake"].to_numpy()))
        return pd.concat(parts)


def rate(rows: pd.DataFrame) -> float:
    """見込みの回収率（物差しの無い点は、買った額からも外す）。"""
    known = rows[rows["見込み"].notna()]
    return float(known["見込み"].sum() / known["stake"].sum()) if known["stake"].sum() else float("nan")
