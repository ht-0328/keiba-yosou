"""2つのモデルの値から、買う馬（単勝と、1着に固定した 馬単・3連単の軸）を選ぶ決まり。"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .late_columns import HORSE_NO, LIKENESS, ODDS_NOW, PAYBACK, TOP3_MODEL
from .late_pick import LatePick

#: 買う馬らしさの線・戻りの見込みの線（研究「地方の直前の材料で買う」で決めた値）。
LIKENESS_LINE = 0.35
PAYBACK_LINE = 0.92
#: 馬単・3連単も買う馬の、買う馬らしさの線。馬単・3連単は単勝より控除が大きいので、買う馬の得が大きくないと元を割る。
COMBO_LIKENESS_LINE = 0.60
#: 3連単の 3着の相手の頭数（2着の相手も数に入る）と、馬単の相手（＝ 3連単の 2着の相手）の頭数。
OPPONENTS = 4
EXACTA_OPPONENTS = 1


@dataclass(frozen=True)
class LateRule:
    """2つがそろって線以上の馬の単勝を買う。そのうち買う馬らしさが ``combo_likeness_line`` 以上の馬だけ、馬単と 3連単も買う。
    相手は、その馬を除いた、全頭の予想の 3着以内の確率（今のオッズを材料にした当日の時点）の高い順（同じ確率なら馬番の若い順）。
    馬単は その馬 → 上から ``exacta_opponents`` 頭。3連単は その馬 → 馬単と同じ相手 → 上から ``opponents`` 頭（2着と同じ馬の組は無い）。
    組のオッズは見ない。3着以内の確率の列が無い表なら、馬単と 3連単は組まない。"""

    likeness_line: float = LIKENESS_LINE
    payback_line: float = PAYBACK_LINE
    opponents: int = OPPONENTS
    exacta_opponents: int = EXACTA_OPPONENTS
    combo_likeness_line: float = COMBO_LIKENESS_LINE

    def chosen(self, scored: pd.DataFrame) -> pd.DataFrame:
        """線を満たす行（何レースぶんでもよい）。"""
        return scored[(scored[LIKENESS] >= self.likeness_line) & (scored[PAYBACK] >= self.payback_line)]

    def closeness(self, race: pd.DataFrame) -> float | None:
        """1レースぶんの表の「線への近さ」: 馬ごとに 2つの値をそれぞれの線で割った小さいほうを取り、その中でいちばん大きい値。
        1 以上なら、2つがそろって線以上の馬（買う馬）がいる。地方の期待度の点数に使う。馬がいなければ None。"""
        return None if race.empty else float(self.ratios(race).max())

    def ratios(self, scored: pd.DataFrame) -> pd.Series:
        """馬ごとの、買う馬らしさ ÷ その線 と 戻りの見込み ÷ その線 の小さいほう（1 以上なら買う馬）。"""
        return pd.concat([scored[LIKENESS] / self.likeness_line, scored[PAYBACK] / self.payback_line], axis=1).min(axis=1)

    def picks(self, race: pd.DataFrame) -> list[LatePick]:
        """1レースぶんの表から、買う馬（買う馬らしさの高い順）。いなければ空。"""
        likely = self._likely_order(race)
        chosen = self.chosen(race).sort_values(LIKENESS, ascending=False)
        return [self._pick(row, likely) for _, row in chosen.iterrows()]

    @staticmethod
    def _likely_order(race: pd.DataFrame) -> list[int]:
        """3着以内の確率の高い順の馬番（確率の無い馬は入れない）。"""
        if TOP3_MODEL not in race.columns:
            return []
        rated = race[race[TOP3_MODEL].notna()]
        return rated.sort_values([TOP3_MODEL, HORSE_NO], ascending=[False, True])[HORSE_NO].astype(int).tolist()

    def _pick(self, row: pd.Series, likely: list[int]) -> LatePick:
        """買う馬1頭。馬単・3連単を買わない馬（買う馬らしさが ``combo_likeness_line`` 未満）は、相手を空にする。"""
        axis = int(row[HORSE_NO])
        if float(row[LIKENESS]) < self.combo_likeness_line:
            return LatePick(axis, float(row[ODDS_NOW]), float(row[LIKENESS]), float(row[PAYBACK]), ())
        others = tuple(no for no in likely if no != axis)
        seconds = others[:self.exacta_opponents]
        return LatePick(axis, float(row[ODDS_NOW]), float(row[LIKENESS]), float(row[PAYBACK]), others[:self.opponents], seconds, seconds)
