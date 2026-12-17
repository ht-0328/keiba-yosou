"""買い目を決めた入力（馬の顔ぶれ・馬ごとのオッズ・人気・確率）を、記録の形にする。"""

from __future__ import annotations

from typing import Any

import pandas as pd

from .calibration_check import CalibrationCheck
from .late_columns import FREE_RANK, HORSE_NO, LIKENESS, MARKET_TOP3, ODDS_NOW, PAYBACK, POPULARITY, TOP3_MODEL, WIN_MODEL
from .late_field import LateField
from .race_calibration import RaceCalibration

_DIGITS = 4


class LateInputRows:
    """``of`` は、オッズの断面の発表月日時分・馬の顔ぶれ・頭数・馬ごとの行を返す。
    馬ごとの行は 馬番・単勝オッズ・人気（同じオッズは同じ人気）・勝つ確率・3着以内の確率（モデルの出した値）・
    そろえた勝つ確率・そろえた3着以内の確率（``RaceCalibration``。印と買い目には使わず、並べて残すだけ）・買う馬らしさ・戻りの見込み・
    同じオッズの馬が来た率・見立ての順位。そろえた値の確かめ（``CalibrationCheck``）で外れた名前も残す。
    通知の表の人気と単勝オッズは、この行の値を使う（確率・人気・支持・◎ の候補を、同じ入力から作る）。
    """

    def __init__(self, calibration: RaceCalibration | None = None, check: CalibrationCheck | None = None) -> None:
        self._calibration = calibration or RaceCalibration()
        self._check = check or CalibrationCheck()

    def of(self, ranked: pd.DataFrame, field: LateField, announced: str) -> dict[str, Any]:
        """``ranked`` は、人気順・見立ての順位・2つのモデルの値・同じオッズの馬が来た率の付いた1レースぶんの表。"""
        win, top3 = self._calibration.win(ranked[WIN_MODEL]), self._calibration.top3(ranked[TOP3_MODEL])
        failed = self._check.failed(ranked[WIN_MODEL], ranked[TOP3_MODEL], win, top3)
        rows = ranked.assign(_win=win, _top3=top3).sort_values(HORSE_NO)
        return {"オッズの発表月日時分": announced, "顔ぶれ": field.to_dict(), "頭数": int(len(ranked)),
                "そろえた確率の確かめで外れたもの": failed, "馬": [self._row(horse) for _, horse in rows.iterrows()]}

    @staticmethod
    def short(field: LateField, announced: str) -> dict[str, Any]:
        """材料不足で型を決められなかったレースの記録（顔ぶれだけ）。"""
        return {"オッズの発表月日時分": announced, "顔ぶれ": field.to_dict(), "頭数": len(field.horses), "馬": []}

    @staticmethod
    def _row(horse: pd.Series) -> dict[str, Any]:
        return {"馬番": int(horse[HORSE_NO]), "単勝オッズ": float(horse[ODDS_NOW]), "人気": int(horse[POPULARITY]),
                "勝つ確率": round(float(horse[WIN_MODEL]), _DIGITS), "3着以内の確率": round(float(horse[TOP3_MODEL]), _DIGITS),
                "そろえた勝つ確率": round(float(horse["_win"]), _DIGITS), "そろえた3着以内の確率": round(float(horse["_top3"]), _DIGITS),
                "買う馬らしさ": round(float(horse[LIKENESS]), _DIGITS), "戻りの見込み": round(float(horse[PAYBACK]), _DIGITS),
                "同じオッズの馬が来た率": round(float(horse[MARKET_TOP3]), _DIGITS),
                "見立ての順位": None if pd.isna(horse[FREE_RANK]) else int(horse[FREE_RANK])}
