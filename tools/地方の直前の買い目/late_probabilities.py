"""直前の買い目の材料にする、全頭の予想の確率（当日の時点と、オッズを使わない出馬表の時点）を1レースぶん出す。"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path

import duckdb
import pandas as pd

from yosou.local_form_aptitude_top3.command.predict_command import PredictCommand
from yosou.shared.feature import PredictionTiming
from yosou.shared.workflow import PROBABILITY, WIN_PROBABILITY

from .late_columns import HORSE_NO, TOP3_FREE, TOP3_MODEL, WIN_FREE, WIN_MODEL

#: 2つのモデルを学んだときと同じ全頭の予想のモデル（学習用の表の予想と同じ作り。本番の通知のモデルとは別）。
PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS = PROJECT / "reports" / "地方競馬の近走と適性から3着以内を予想" / "models-2024検証"
_HORSE_NO = "馬番"
#: 全頭の予想の表の確率の列 → 材料の表の列（当日の時点と、出馬表の時点）。
_RACE_DAY_COLUMNS: dict[str, str] = {WIN_PROBABILITY: WIN_MODEL, PROBABILITY: TOP3_MODEL}
_FREE_COLUMNS: dict[str, str] = {WIN_PROBABILITY: WIN_FREE, PROBABILITY: TOP3_FREE}


class LateProbabilities:
    """予想は地方の予想モデルの ``PredictCommand`` を、時点を変えて2回呼ぶ（同じ接続なので事実表を作るのは1回）。

    当日の時点は、渡した単勝オッズ（``odds``。買い目を決めるオッズの断面の値。人気や 1〜3番人気の支持を作るのと同じ値）を材料にし、
    券種のオッズ（N）は取り込んであっても使わないモデルで出す（``PredictCommand.pool_free_prediction``）。``odds`` を渡さなければ、
    元DB のいちばん新しい断面の単勝オッズを使う（買い目を決める断面と時刻がずれることがある）。``odds`` に無い出走馬は、単勝オッズが無いまま予想される
    （呼ぶ側が、馬の顔ぶれの突き合わせ ``LateField`` で材料不足に分ける）。学習用の表の当日の予想は、券種のオッズを消した元DB の写しで作ったので、
    2つのモデルは N を使わないモデルの確率の出方を学んでいる。N を使うモデルの確率を渡すと、学んだときより予想と市場の差が大きく出て、
    線を越える馬が増える。馬体重がまだ無ければ予想モデルの誤り（``ValueError`` など）がそのまま出る。
    """

    def __init__(self, models: Path = DEFAULT_MODELS, command: PredictCommand | None = None) -> None:
        self._models = models
        self._command = command or PredictCommand()

    def of(self, con: duckdb.DuckDBPyConnection, rid: str, db_path: Path | None = None,
           odds: Mapping[int, float] | None = None) -> pd.DataFrame:
        """列は ``horse_no``・``win_model``・``top3_model``・``win_free``・``top3_free``。``odds`` は 馬番 → 当日の予想に渡す単勝オッズ。"""
        race_day = self._command.pool_free_prediction(con, self._arguments(rid, db_path, PredictionTiming.RACE_DAY, odds))
        free = self._command.prediction(con, self._arguments(rid, db_path, PredictionTiming.THURSDAY))
        return self._columns(race_day, PredictionTiming.RACE_DAY, _RACE_DAY_COLUMNS).merge(
            self._columns(free, PredictionTiming.THURSDAY, _FREE_COLUMNS), on=HORSE_NO, how="left")

    def _arguments(self, rid: str, db_path: Path | None, timing: PredictionTiming,
                   odds: Mapping[int, float] | None = None) -> argparse.Namespace:
        """予想モデルの predict に渡す引数。単勝オッズは ``--odds`` と同じ「馬番:オッズ」の形で渡す（無ければ渡さない）。"""
        given = [f"{int(horse_no)}:{float(value)}" for horse_no, value in sorted(odds.items())] if odds else None
        return argparse.Namespace(rid=rid, date=None, venue=None, race=None, timing=timing, odds=given, models=self._models, db=db_path)

    def _columns(self, prediction: pd.DataFrame, timing: PredictionTiming, names: dict[str, str]) -> pd.DataFrame:
        """全頭の予想の表から、馬番と確率の列を、材料の表の列名にして取り出す（馬番の無い行は外す）。"""
        missing = [column for column in names if column not in prediction.columns]
        if missing:
            raise LookupError(f"全頭の予想（{timing.label}）に列がありません: {'・'.join(missing)}（モデル: {self._models}）")
        frame = prediction[[_HORSE_NO, *names]].rename(columns={_HORSE_NO: HORSE_NO, **names})
        frame[HORSE_NO] = pd.to_numeric(frame[HORSE_NO], errors="coerce")
        return frame.dropna(subset=[HORSE_NO]).astype({HORSE_NO: int})
