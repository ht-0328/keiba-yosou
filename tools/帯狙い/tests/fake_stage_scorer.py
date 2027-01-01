"""テスト用の、段ごとの点数を返す偽の部品。"""

from __future__ import annotations

import pandas as pd


class FakeStageScorer:
    """``StageScorer.score`` と同じ形で、材料の表の列 ``力`` をそのまま s1 に、その半分を s2・s3 に入れて返す。聞かれた年を ``asked`` に残す。"""

    def __init__(self) -> None:
        self.asked: list[int] = []

    def score(self, features: pd.DataFrame, year: int) -> pd.DataFrame:
        self.asked.append(year)
        return pd.DataFrame({"s1": features["力"], "s2": features["力"] / 2, "s3": features["力"] / 2}, index=features.index)
