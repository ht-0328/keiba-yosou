"""勝負のレースの線と、勝負のレースの買い目（単勝と、1着に固定した 馬単・3連単）の決まり。"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .late_columns import HORSE_NO, LIKENESS, ODDS_NOW, PAYBACK
from .late_pick import LatePick

#: 勝負のレースの頭数の下の線。10頭以下のレースは、同じ線を満たしても元を割る。
FIELD_MIN = 11
#: 軸の馬の、買う馬らしさの線・戻りの見込みの線。
LIKENESS_LINE = 0.60
PAYBACK_LINE = 1.0
#: 3連単の 3着の相手の頭数（2着の相手も数に入る）と、馬単の相手（＝ 3連単の 2着の相手）の頭数。
OPPONENTS = 4
EXACTA_OPPONENTS = 1


@dataclass(frozen=True)
class LateRule:
    """軸は、消 を除いた馬の中で買う馬らしさがいちばん高い馬（1レースに1頭）。頭数が ``field_min`` 以上で、軸の2つの値がそろって線以上のレースが
    勝負のレース。買い目は 単勝 軸・馬単 軸 → 相手の上から ``exacta_opponents`` 頭・3連単 軸 → 馬単と同じ相手 → 相手の上から ``opponents`` 頭
    （2着と同じ馬の組は無い）。相手の並びは、印を付ける側（``LateMarkRule``）が決めた ○▲△△ の順。組のオッズは見ない。"""

    field_min: int = FIELD_MIN
    likeness_line: float = LIKENESS_LINE
    payback_line: float = PAYBACK_LINE
    opponents: int = OPPONENTS
    exacta_opponents: int = EXACTA_OPPONENTS

    def head(self, alive: pd.DataFrame) -> pd.Series | None:
        """``alive``（消 を除いた1レースぶんの表）の、買う馬らしさがいちばん高い馬（同じ値なら馬番の若い馬）。馬がいなければ None。"""
        rated = alive[alive[LIKENESS].notna()]
        if rated.empty:
            return None
        return rated.sort_values([LIKENESS, HORSE_NO], ascending=[False, True]).iloc[0]

    def closeness(self, head: pd.Series, field: int) -> float:
        """線への近さ: 買う馬らしさ ÷ その線・戻りの見込み ÷ その線・頭数 ÷ その線 のいちばん小さい値。1 以上なら勝負のレース。地方の期待度の点数に使う。"""
        return float(min(head[LIKENESS] / self.likeness_line, head[PAYBACK] / self.payback_line, field / self.field_min))

    def battle(self, head: pd.Series, field: int) -> bool:
        return field >= self.field_min and float(head[LIKENESS]) >= self.likeness_line and float(head[PAYBACK]) >= self.payback_line

    def skip_reason(self, head: pd.Series, field: int) -> str:
        """見送りの理由（線に届かなかったものを全部書く）。勝負のレースなら空。"""
        short = []
        if field < self.field_min:
            short.append(f"{field}頭（{self.field_min}頭以上で買う）")
        if float(head[LIKENESS]) < self.likeness_line:
            short.append(f"買う馬らしさ {float(head[LIKENESS]):.2f}（{self.likeness_line:.2f} 以上で買う）")
        if float(head[PAYBACK]) < self.payback_line:
            short.append(f"戻りの見込み {float(head[PAYBACK]):.2f}（{self.payback_line:.2f} 以上で買う）")
        return "・".join(short)

    def pick(self, head: pd.Series, order: list[int]) -> LatePick:
        """勝負のレースの買う馬。``order`` は相手の並び（○▲△△ の馬番）。"""
        seconds = tuple(order[:self.exacta_opponents])
        return LatePick(int(head[HORSE_NO]), float(head[ODDS_NOW]), float(head[LIKENESS]), float(head[PAYBACK]),
                        tuple(order[:self.opponents]), seconds, seconds)
