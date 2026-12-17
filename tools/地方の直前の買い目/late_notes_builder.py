"""直前の買い目と一緒に残す記録（入力・目的ごとの候補・モデルの組ごとの判断）を作る。"""

from __future__ import annotations

import pandas as pd

from .late_candidates import LateCandidates
from .late_field import LateField
from .late_flow import LateFlow
from .late_input_rows import LateInputRows
from .late_notes import LateNotes
from .late_seed_judgments import LateSeedJudgments


class LateNotesBuilder:
    """部品を順に呼ぶだけ。``of`` は、買い目を決めたのと同じ表（``scored``。2つのモデルの値と、同じオッズの馬が来た率の付いた1レースぶん）と
    同じ流れ（``LateFlow.parts``）から、入力（``LateInputRows``）・候補（``LateCandidates``）・モデルの組ごとの判断（``LateSeedJudgments``。
    ``features`` は、モデルに渡した特徴量の表）を作る。``short`` は、材料不足で型を決められなかったレースの記録（顔ぶれだけ）。"""

    def __init__(self, flow: LateFlow, judgments: LateSeedJudgments, rows: LateInputRows | None = None,
                 candidates: LateCandidates | None = None) -> None:
        self._flow = flow
        self._judgments = judgments
        self._rows = rows or LateInputRows()
        self._candidates = candidates or LateCandidates()

    def of(self, scored: pd.DataFrame, features: pd.DataFrame, field: LateField, announced: str) -> LateNotes:
        ranked, dangers, head = self._flow.parts(scored)
        return LateNotes(self._rows.of(ranked, field, announced), self._candidates.of(ranked, dangers, head),
                         self._judgments.of(features, self._flow.judge(scored)))

    def short(self, field: LateField, announced: str) -> LateNotes:
        return LateNotes(self._rows.short(field, announced))
