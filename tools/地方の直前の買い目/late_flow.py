"""1レースの印と買い目を決める流れ: 消 → 人気の割れ具合 → 軸 → 型（勝負か見送りか）→ 印 → 買い目。"""

from __future__ import annotations

import pandas as pd

from .favorite_share import FavoriteShare
from .late_bets import BATTLE, SKIP, LateBets
from .late_columns import FREE_RANK, HORSE_NO, LIKENESS, ODDS_NOW, PAYBACK, POPULARITY, TOP3_FREE
from .late_danger import LateDanger
from .late_hole import LateHole
from .late_judgment import LateJudgment
from .late_mark_rule import LateMarkRule
from .late_rule import LateRule


class LateFlow:
    """``race`` は1レースぶんの表（1頭1行。2つのモデルの値 ``LIKENESS``・``PAYBACK`` と、同じオッズの馬が来た率 ``MARKET_TOP3`` の付いたもの）。
    頭数は、この表の行の数（今の断面にオッズがあり、当日の予想のある馬）。

    1. 消: 危険な人気馬（``LateDanger``）を先に決めて、軸・印・買い目から除く。
    2. 人気の割れ具合: 頭数と、1〜3番人気の支持（``FavoriteShare``。人気がどれだけ割れているか）。
    3. 軸: 1番人気と 消 を除いた馬の、買う馬らしさ1位（``LateRule.head``）。
    4. 型: 荒れそうなレースで、軸の2つの値がそろって線以上なら「勝負」、そうでなければ「見送り」（``LateRule.battle``）。
    5. 印: ``LateMarkRule``（どのレースでも ◎ は軸）。
    6. 買い目: 勝負のレースだけ（``LateRule.pick``）。見送りのレースは、印と見送りの理由だけ。"""

    def __init__(self, rule: LateRule | None = None, danger: LateDanger | None = None, hole: LateHole | None = None,
                 marks: LateMarkRule | None = None, share: FavoriteShare | None = None) -> None:
        self._rule = rule or LateRule()
        self._danger = danger or LateDanger()
        self._hole = hole or LateHole()
        self._marks = marks or LateMarkRule()
        self._share = share or FavoriteShare()

    @property
    def rule(self) -> LateRule:
        return self._rule

    def decide(self, race: pd.DataFrame, announced: str = "") -> LateBets:
        ranked, dangers, head = self.parts(race)
        if head is None:
            return LateBets.none("1番人気と 消 を除くと、2つの見込みのある馬がいない")
        field, share = len(ranked), self._share.of(ranked)
        marks, opponents = self._marks.assign(ranked, dangers, self._hole.mask(ranked), head)
        closeness = self._rule.closeness(head, field, share)
        if not self._rule.battle(head, field, share):
            return LateBets((), self._rule.skip_reason(head, field, share), announced, closeness, SKIP, marks, share)
        return LateBets((self._rule.pick(head, opponents),), "", announced, closeness, BATTLE, marks, share)

    def parts(self, race: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series | None]:
        """順位の列を足した表・消 の行が真の並び・軸の馬の行（いなければ None）。記録（候補・入力）を作る側も、同じものを使う。"""
        ranked = self.ranked(race)
        dangers = self._danger.mask(ranked)
        return ranked, dangers, self._rule.head(ranked[~dangers])

    def judge(self, race: pd.DataFrame) -> LateJudgment | None:
        """判断のまとめ（軸・型・線までの差・見送りの理由。買い目は作らない）。軸がいなければ None。モデルの組ごとの判断を比べるのに使う。"""
        ranked, _, head = self.parts(race)
        if head is None:
            return None
        field, share = len(ranked), self._share.of(ranked)
        battle = self._rule.battle(head, field, share)
        likeness, payback = float(head[LIKENESS]), float(head[PAYBACK])
        return LateJudgment(int(head[HORSE_NO]), BATTLE if battle else SKIP, likeness, payback, likeness - self._rule.likeness_line,
                            payback - self._rule.payback_line, "" if battle else self._rule.skip_reason(head, field, share), battle)

    def closest(self, race: pd.DataFrame) -> tuple[int, float] | None:
        """軸の馬番と、線への近さ（期待度ごとの成績を数えるときに使う）。軸がいなければ None。"""
        ranked, _, head = self.parts(race)
        return None if head is None else (int(head[HORSE_NO]), self._rule.closeness(head, len(ranked), self._share.of(ranked)))

    @staticmethod
    def ranked(race: pd.DataFrame) -> pd.DataFrame:
        """人気順（今の単勝オッズの低い順）と、見立ての順位（出馬表の時点の予想の 3着以内の確率の高い順）を足す。同じ値は同じ順位。"""
        return race.assign(**{POPULARITY: race[ODDS_NOW].rank(method="min"), FREE_RANK: race[TOP3_FREE].rank(method="min", ascending=False)})
