"""そろえた確率の誤差の表: モデルの出した確率と、レース全体でそろえた確率を、同じ馬で比べる。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from 共通.bootstrap_interval import BootstrapInterval
from 共通.render import Table

from .late_bets import LateBets
from .late_note_data import LateNoteData

HEADERS: tuple[str, ...] = ("対象", "物差し", "レース", "頭", "モデルの出した確率", "そろえた確率", "差", "差の95%の幅")
#: 3着以内と見る着順。
_PLACES = 3
#: 対数を取るときの端。
_EDGE = 1e-6
#: 対象 → （モデルの出した確率の鍵, そろえた確率の鍵, 当たりと見る着順）。
_TARGETS: dict[str, tuple[str, str, int]] = {"勝つ確率": ("勝つ確率", "そろえた勝つ確率", 1), "3着以内の確率": ("3着以内の確率", "そろえた3着以内の確率", _PLACES)}


class NoteCalibrationTable:
    """数えるのは、入力の記録があり、入力の全頭に着順の付いたレース（取消・中止の馬がいたレースは、頭数が変わっているので入れない。外した数は注に書く）。
    物差しは、各馬の誤差の二乗の平均（Brier）と、対数の誤差の平均（Log loss）。どちらも小さいほど良い。
    差は そろえた確率 − モデルの出した確率（マイナスなら、そろえたほうが誤差が小さい）。幅は、同じ開催日の馬をまとめて選び直して出す 95% の幅。"""

    def __init__(self, interval: BootstrapInterval | None = None) -> None:
        self._interval = interval or BootstrapInterval(confidence=0.95)

    def table(self, data: LateNoteData) -> Table:
        horses, dropped = self._horses(data)
        lines = [self._line(target, measure, horses, raw, fitted, places)
                 for target, (raw, fitted, places) in _TARGETS.items() for measure in ("Brier", "Log loss")]
        note = f"取消・中止の馬がいて入れなかったレース {dropped}。差は そろえた確率 − モデルの出した確率（マイナスなら、そろえたほうが良い）。"
        return Table(list(HEADERS), lines, title="そろえた確率の誤差", note=note)

    def _line(self, target: str, measure: str, horses: pd.DataFrame, raw: str, fitted: str, places: int) -> list[Any]:
        if horses.empty:
            return [target, measure, 0, 0, "—", "—", "—", "—"]
        hit = (horses["finish"] <= places).astype(float)
        before, after = self._errors(measure, horses[raw], hit), self._errors(measure, horses[fitted], hit)
        ones = pd.Series(1.0, index=horses.index)
        low, high = self._interval.difference(horses["day"], ones, before, ones, after)
        return [target, measure, int(horses["race_id"].nunique()), len(horses), f"{before.mean():.6f}", f"{after.mean():.6f}",
                f"{after.mean() - before.mean():+.6f}", f"{low:+.6f}〜{high:+.6f}"]

    @staticmethod
    def _errors(measure: str, probability: pd.Series, hit: pd.Series) -> pd.Series:
        """馬ごとの誤差。"""
        if measure == "Brier":
            return (probability - hit) ** 2
        clipped = probability.clip(_EDGE, 1 - _EDGE)
        return -(hit * np.log(clipped) + (1 - hit) * np.log(1 - clipped))

    @classmethod
    def _horses(cls, data: LateNoteData) -> tuple[pd.DataFrame, int]:
        """（1頭1行の表, 取消・中止の馬がいて入れなかったレースの数）。列は レースID・開催日・着順と、``_TARGETS`` の確率の列。"""
        finish_of = data.finish_of()
        races = [cls._race(rid, bets, finish_of) for rid, bets in data.saved if rid in data.finished and cls._noted(bets)]
        whole = [race for race in races if race is not None]
        columns = ["race_id", "day", "finish", *(name for raw, fitted, _ in _TARGETS.values() for name in (raw, fitted))]
        frame = pd.concat(whole, ignore_index=True) if whole else pd.DataFrame(columns=columns)
        return frame, len(races) - len(whole)

    @staticmethod
    def _noted(bets: LateBets) -> bool:
        """馬ごとの入力の記録（そろえた確率つき）があるか。"""
        horses = (bets.notes.inputs or {}).get("馬", []) if bets.notes is not None else []
        return bool(horses) and "そろえた勝つ確率" in horses[0]

    @staticmethod
    def _race(rid: str, bets: LateBets, finish_of: dict[tuple[str, int], int]) -> pd.DataFrame | None:
        """1レースぶんの行。着順の付かなかった馬がいれば None。"""
        frame = pd.DataFrame(bets.notes.inputs["馬"])
        finish = frame["馬番"].map(lambda horse_no: finish_of.get((rid, int(horse_no))))
        if finish.isna().any():
            return None
        return frame.assign(race_id=rid, day=rid[:8], finish=finish.astype(int))
