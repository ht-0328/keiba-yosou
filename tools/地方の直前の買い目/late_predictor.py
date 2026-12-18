"""1レースの材料（オッズの断面と全頭の予想の確率）から、印と直前の買い目を決める。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any
from dataclasses import replace

import pandas as pd

from .late_bets import LateBets
from .late_columns import FIELD_SIZE, HORSE_NO, ODDS_NOW, RACE_DATE, RACE_ID, WIN_MODEL
from .late_features import LateFeatures
from .late_field import LateField
from .late_flow import LateFlow
from .late_input_rows import LateInputRows
from .late_models import LateModels
from .late_notes_builder import LateNotesBuilder
from .late_seed_judgments import LateSeedJudgments, Scorer
from .market_scale import MarketScale

#: 買い目を決める最少の頭数（学習用の表と同じ。これより少ないレースは学んでいない）。
MIN_HEADS = 5


class LatePredictor:
    """``snapshot`` は ``OddsSnapshotRepository.load`` の表（馬ごとのオッズの断面）、``probabilities`` は ``LateProbabilities.of`` の表。
    先に馬の顔ぶれを1度決める（``LateField``。断面の馬と、当日の予想のある馬を突き合わせる）。出馬表にいない馬のオッズは取消として除き、
    オッズの無い出走馬がいる・同じ時刻に違うオッズがあるときは、そのまま進めず「材料不足」の「なし」にする。
    そろった顔ぶれで2つを馬番で結び、頭数はその数にする。2つのモデルの値（``LateModels``）と、同じオッズの馬が来た率（``MarketScale``）を
    付けてから、印と買い目を決める流れ（``LateFlow``）に渡す。断面が無い・頭数が足りないときも理由つきの「なし」。
    買い目と一緒に、入力・目的ごとの候補・モデルの組ごとの判断の記録（``LateNotes``）を付ける。``checks`` は、判断を比べるモデルの組
    （名前とモデル。買い目には使わない）。``model`` は、モデルを見分ける情報（学んだ日・種など。記録に残す）。"""

    def __init__(self, models: LateModels, scale: MarketScale, flow: LateFlow | None = None, features: LateFeatures | None = None,
                 checks: Sequence[tuple[str, Scorer]] = (), model: Mapping[str, Any] | None = None) -> None:
        self._models = models
        self._scale = scale
        self._flow = flow or LateFlow()
        self._features = features or LateFeatures()
        self._notes = LateNotesBuilder(self._flow, LateSeedJudgments(self._flow, scale, checks), LateInputRows(model=model))

    def bets(self, rid: str, snapshot: pd.DataFrame, probabilities: pd.DataFrame) -> LateBets:
        if snapshot.empty:
            return LateBets.none("時系列オッズの断面がまだ無い")
        announced = str(snapshot["announced"].max())
        field = LateField.of(snapshot, probabilities.loc[probabilities[WIN_MODEL].notna(), HORSE_NO])
        if field.problem:
            return LateBets.none(field.problem, self._notes.short(field, announced))
        material = self.material(rid, field.narrowed(snapshot), probabilities)
        if len(material) < MIN_HEADS:
            return LateBets.none(f"オッズと予想のそろった馬が {len(material)} 頭（{MIN_HEADS} 頭未満）", self._notes.short(field, announced))
        features = self._features.build(material)
        scored = self._scale.attach(self._models.score(features))
        return replace(self._flow.decide(scored, announced), notes=self._notes.of(scored, features, field, announced))

    @staticmethod
    def material(rid: str, snapshot: pd.DataFrame, probabilities: pd.DataFrame) -> pd.DataFrame:
        """材料の表（``MATERIAL_COLUMNS``）。今の断面にオッズがあり、当日の予想のある馬だけ。"""
        merged = snapshot[snapshot[ODDS_NOW] > 0].merge(probabilities, on=HORSE_NO, how="inner")
        day = f"{rid[:4]}-{rid[4:6]}-{rid[6:8]}"
        return merged.assign(**{RACE_ID: rid, RACE_DATE: day, FIELD_SIZE: len(merged)})
