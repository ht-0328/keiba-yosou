"""3連複が大荒れの見込みのレースで買う組を選ぶ: 自信があれば馬連 ◎−印 の割安な組、なければ3連複の ◎か○を含む印の組（割安でない組を除く）。"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any

from 今週の予想.combo_bargain import ComboBargain
from 今週の予想.forecast_columns import TRIO_UPSET
from 今週の予想.own_view import own_win_rank
from 今週の予想.race_marks import RaceMarks

#: 3連複の荒れ具合（予想の JSON の ``trio_upset``。``TrioUpsetJudge`` が決めたもの）がこの値のレースだけ買う。
BIG_UPSET = "大荒れ"
#: このレースで実際にやることの名前（型の狙いと並べて出す）。
BIG_UPSET_AIM = "大荒れ狙い"
#: 自信ありにする線: ◎ の見立て（オッズを見ない予想の1着の確率）のレース内順位がこの順位以内（期待値と見立ての両方が ◎ を推している）。
CONFIDENT_OWN_RANK = 2
#: 自信ありで買う馬連 ◎−印 の組の割安さの線と、自信なしで買う3連複の組の割安さの線（1.0 未満の組は、予想がオッズより来ないと見ている組）。
QUINELLA_LINE = 1.3
TRIO_LINE = 1.0
#: 印の頭数（○▲△△ と 注）と、出走の頭数の下限。そろわないレースは買わない（過去の確かめと同じ）。
MATES, NOTES, MIN_FIELD = 4, 2, 8
#: 券種の名前（払戻を引くときの名前）。
QUINELLA, TRIO = "馬連", "3連複"


@dataclass(frozen=True)
class BigUpsetPick:
    """3連複が大荒れの見込みのレースで買う組。買わないレースは ``combos`` が空で、大荒れのレースなら ``reason`` に買わない理由
    （大荒れでないレースは理由も空）。

    - 自信あり（◎ が見立てでも ``CONFIDENT_OWN_RANK`` 位以内）: 馬連 ◎−○▲△△注注 のうち、割安さ（``ComboBargain``）が ``QUINELLA_LINE`` 以上の組。
    - 自信なし: ◎○▲△△注注 の7頭から選ぶ3頭の組のうち、◎ か ○ を含み、割安さが ``TRIO_LINE`` 以上の組の3連複（ふつう 15〜20点）。
    自信があるときは少ない点数で、自信がないときは広く買う（利用者の考え）。線の決め方は、設計書「買うレースと買い目を決める」08 の 2。

    例: ◎5（見立て 2位）・○3 ▲8 △11 △2・注 6 13 なら、馬連 5−3・5−8・… のうち割安さ 1.3 以上の組（自信あり）。
    """

    ticket_type: str = ""
    combos: tuple[tuple[int, ...], ...] = ()
    own_rank: int | None = None
    reason: str = ""

    @classmethod
    def of(cls, forecast: dict[str, Any], marks: RaceMarks) -> BigUpsetPick:
        if forecast.get(TRIO_UPSET) != BIG_UPSET or marks.top is None:
            return cls()
        if len(marks.mates) < MATES or len(marks.notes) < NOTES:
            return cls(reason=f"3連複は{BIG_UPSET}の見込みだが、印の馬（○▲△△注注）がそろわない")
        bargain = ComboBargain.of(forecast)
        if bargain is None or bargain.field < MIN_FIELD:
            return cls(reason=f"3連複は{BIG_UPSET}の見込みだが、{MIN_FIELD}頭以上で見立てと単勝オッズがそろうレースだけ買う")
        rank = own_win_rank(forecast).get(marks.top)
        partners = (*marks.mates, *marks.notes)
        if rank is not None and rank <= CONFIDENT_OWN_RANK:
            pairs = [tuple(sorted((marks.top, partner))) for partner in partners]
            return cls._found(QUINELLA, tuple(pair for pair in pairs if bargain.ratio(pair) >= QUINELLA_LINE), rank)
        trios = [trio for trio in combinations(sorted((marks.top, *partners)), 3) if {marks.top, marks.mates[0]} & set(trio)]
        return cls._found(TRIO, tuple(trio for trio in trios if bargain.ratio(trio) >= TRIO_LINE), rank)

    @property
    def confident(self) -> bool:
        """自信あり（馬連で絞る）か。"""
        return self.ticket_type == QUINELLA

    @property
    def why(self) -> str:
        """買い方の理由（通知の買い目の行のかっこの中）。買わなければ空。"""
        if not self.combos:
            return ""
        rank = f"見立て {self.own_rank}位" if self.own_rank is not None else "見立てなし"
        if self.confident:
            return f"3連複は{BIG_UPSET}の見込み。◎ は{rank}で自信ありなので、馬連 ◎−印 の割安な組に絞る"
        return f"3連複は{BIG_UPSET}の見込み。◎ は{rank}で自信がないので、◎か○を含む印の組を広く（割安でない組は除く）"

    @classmethod
    def _found(cls, ticket_type: str, combos: tuple[tuple[int, ...], ...], rank: int | None) -> BigUpsetPick:
        """選んだ組。1つも無ければ買わない理由だけ。"""
        if not combos:
            return cls(reason=f"3連複は{BIG_UPSET}の見込みだが、{ticket_type}の割安な組が無い", own_rank=rank)
        return cls(ticket_type, combos, rank)
