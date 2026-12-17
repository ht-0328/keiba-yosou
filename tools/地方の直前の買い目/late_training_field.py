"""学習用の表から、通知のときと同じ条件にならないレースを外す。"""

from __future__ import annotations

import pandas as pd

from .late_columns import FIELD_SIZE, RACE_ID
from .late_predictor import MIN_HEADS

#: 外す理由。
ROWS_DIFFER = "行の数と頭数が違う"
TOO_FEW = f"{MIN_HEADS}頭未満"


class LateTrainingField:
    """通知のとき（``LatePredictor``）は、馬の顔ぶれがそろったレースだけで型を決め、頭数はその馬の数で、``MIN_HEADS`` 頭未満のレースは決めない。
    学ぶときも同じ条件にする: 行の数（オッズと予想のそろった馬の数）が頭数の列と違うレースと、``MIN_HEADS`` 頭未満のレースは使わない。
    行の数が頭数と違うレースは、馬が欠けたまま市場の見立て（オッズの逆数の合計など）を作っていて、通知のときには出ない形の特徴量になる。

    ``keep`` は使う行、``excluded`` は 外した理由 → レース数（学んだ条件に残す）。``rows`` は特徴量を作ったあとの表（買える馬だけの行）。
    """

    def keep(self, rows: pd.DataFrame) -> pd.DataFrame:
        return rows[~self._reasons(rows).notna()].reset_index(drop=True)

    def excluded(self, rows: pd.DataFrame) -> dict[str, int]:
        reasons = self._reasons(rows)
        races = rows.assign(_reason=reasons).dropna(subset=["_reason"]).drop_duplicates(RACE_ID)
        return {reason: int(count) for reason, count in races["_reason"].value_counts().sort_index().items()}

    @staticmethod
    def _reasons(rows: pd.DataFrame) -> pd.Series:
        """行ごとの、そのレースを外す理由（外さないレースの行は欠損）。頭数が足りないレースは、その理由を先に書く。"""
        counts = rows.groupby(rows[RACE_ID].astype(str))[RACE_ID].transform("size")
        reasons = pd.Series(None, index=rows.index, dtype=object)
        reasons[counts != rows[FIELD_SIZE].astype(int)] = ROWS_DIFFER
        reasons[counts < MIN_HEADS] = TOO_FEW
        return reasons
