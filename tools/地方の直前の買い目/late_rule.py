"""勝負のレースの線と、勝負のレースの買い目（◎ が勝つ 単勝・馬単・3連単 と、◎ が3着以内に来る ワイド・馬連・3連複）の決まり。"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .late_columns import HORSE_NO, LIKENESS, ODDS_NOW, PAYBACK, POPULARITY
from .late_pick import LatePick

#: 荒れそうなレースの線: 頭数がこの値以上で、1〜3番人気の支持（``FavoriteShare``）がこの値未満。人気が割れた多頭数のレースだけで勝負する。
FIELD_MIN = 11
SHARE_LINE = 0.70
#: 軸にしてよい馬の人気（2番人気以下。1番人気は軸にしない）。
HEAD_POPULARITY_FROM = 2
#: 軸の馬の、買う馬らしさの線・戻りの見込みの線。
LIKENESS_LINE = 0.55
PAYBACK_LINE = 1.0
#: 3連単の 3着・3連複の 3頭めの相手の頭数（近い相手も数に入る）と、近い相手（馬単・ワイド・馬連の相手 ＝ 3連単の 2着 ＝ 3連複の 2頭め）の頭数。
OPPONENTS = 4
NEAR_OPPONENTS = 1
#: 見送りのレースの線への近さの上の端（丸めても 1 にならない値）。
_JUST_SHORT = 0.9999


@dataclass(frozen=True)
class LateRule:
    """軸は、1番人気と 消 を除いた馬の中で買う馬らしさがいちばん高い馬（1レースに1頭。どのレースでも同じ決め方）。
    荒れそうなレース（頭数が ``field_min`` 以上で、1〜3番人気の支持が ``share_line`` 未満）で、軸の2つの値がそろって線以上のレースが勝負のレース。
    買い目は 単勝 軸・馬単 軸 → 近い相手・3連単 軸 → 近い相手 → 相手・ワイド 軸 − 近い相手・馬連 軸 − 近い相手・3連複 軸 − 近い相手 − 相手。
    近い相手は相手の並びの上から ``near_opponents`` 頭、相手は上から ``opponents`` 頭（同じ馬が2回入る組は無い）。
    相手の並びは、印を付ける側（``LateMarkRule``）が決めた ○▲△△ の順。組のオッズは見ない。"""

    field_min: int = FIELD_MIN
    share_line: float = SHARE_LINE
    likeness_line: float = LIKENESS_LINE
    payback_line: float = PAYBACK_LINE
    opponents: int = OPPONENTS
    near_opponents: int = NEAR_OPPONENTS
    head_popularity_from: int = HEAD_POPULARITY_FROM

    def head(self, alive: pd.DataFrame) -> pd.Series | None:
        """``alive``（消 を除いた、人気順の付いた1レースぶんの表）の、軸にしてよい人気の馬のうち、買う馬らしさがいちばん高い馬
        （同じ値なら馬番の若い馬）。馬がいなければ None。"""
        rated = alive[alive[LIKENESS].notna() & (alive[POPULARITY] >= self.head_popularity_from)]
        if rated.empty:
            return None
        return rated.sort_values([LIKENESS, HORSE_NO], ascending=[False, True]).iloc[0]

    def closeness(self, head: pd.Series, field: int, share: float) -> float:
        """線への近さ: 買う馬らしさ ÷ その線・戻りの見込み ÷ その線・頭数 ÷ その線・支持の線 ÷ 1〜3番人気の支持 のいちばん小さい値。
        1 以上なら勝負のレース（見送りのレースは 1 未満にそろえる）。地方の期待度の点数に使う。"""
        ratio = float(min(head[LIKENESS] / self.likeness_line, head[PAYBACK] / self.payback_line, field / self.field_min, self.share_line / share))
        return ratio if self.battle(head, field, share) else min(ratio, _JUST_SHORT)

    def battle(self, head: pd.Series, field: int, share: float) -> bool:
        upset = field >= self.field_min and share < self.share_line
        return upset and float(head[LIKENESS]) >= self.likeness_line and float(head[PAYBACK]) >= self.payback_line

    def skip_reason(self, head: pd.Series, field: int, share: float) -> str:
        """見送りの理由（線に届かなかったものを全部書く）。勝負のレースなら空。"""
        short = []
        if field < self.field_min:
            short.append(f"{field}頭（{self.field_min}頭以上で買う）")
        if share >= self.share_line:
            short.append(f"1〜3番人気の支持 {share:.1%}（{self.share_line:.0%} 未満で買う）")
        if float(head[LIKENESS]) < self.likeness_line:
            short.append(f"買う馬らしさ {float(head[LIKENESS]):.2f}（{self.likeness_line:.2f} 以上で買う）")
        if float(head[PAYBACK]) < self.payback_line:
            short.append(f"戻りの見込み {float(head[PAYBACK]):.2f}（{self.payback_line:.2f} 以上で買う）")
        return "・".join(short)

    def pick(self, head: pd.Series, order: list[int]) -> LatePick:
        """勝負のレースの買う馬。``order`` は相手の並び（○▲△△ の馬番）。"""
        near = tuple(order[:self.near_opponents])
        return LatePick(int(head[HORSE_NO]), float(head[ODDS_NOW]), float(head[LIKENESS]), float(head[PAYBACK]),
                        tuple(order[:self.opponents]), near, near, near)
