"""3連複が大荒れの見込みのレースで買う組を選ぶ: ◎か○を含む印の3連複の組のうち、大穴（単勝 20倍以上の馬）が入る組（割安さの足りない組を除く）。"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any

from 今週の予想.combo_bargain import ComboBargain
from 今週の予想.forecast_columns import TRIO_UPSET
from 今週の予想.longshot_odds import LONGSHOT_ODDS_WORDS, is_longshot, win_odds
from 今週の予想.own_view import own_win_rank
from 今週の予想.race_marks import RaceMarks

#: 3連複の荒れ具合（予想の JSON の ``trio_upset``。``TrioUpsetJudge`` が決めたもの）がこの値のレースだけ買う。
BIG_UPSET = "大荒れ"
#: ◎ の見立て（オッズを見ない予想の1着の確率）のレース内順位がこの順位以内のレースは買わない（期待値と見立ての両方が ◎ を推していて、
#: 印の人気薄まで広げる形に合わない。◎ から馬連で絞る形は、過去の確かめで採らなかった）。
AGREED_OWN_RANK = 2
#: 買う3連複の組の割安さの線（予想から見た組の確率が、オッズから見た確率のこの倍率以上の組だけを買う）。
TRIO_LINE = 1.3
#: 印の頭数（○▲△△ と 注）と、出走の頭数の下限。そろわないレースは買わない（過去の確かめと同じ）。
MATES, NOTES, MIN_FIELD = 4, 2, 8
#: 券種の名前（払戻を引くときの名前）。
TRIO = "3連複"


@dataclass(frozen=True)
class BigUpsetPick:
    """3連複が大荒れの見込みのレースで買う組。買わないレースは ``combos`` が空で、大荒れのレースなら ``reason`` に買わない理由
    （大荒れでないレースは理由も空）。

    ◎○▲△△ と 注 の馬から選ぶ3頭の組のうち、◎ か ○ を含み、大穴（単勝 ``longshot_odds.LONGSHOT_ODDS`` 倍以上の馬）が1頭以上入り、
    割安さ（``ComboBargain``。消 を除いた馬で出す）が ``TRIO_LINE`` 以上の組の3連複（ふつう 5〜15点）。大穴の入らない組（人気馬だけの組）は、
    大荒れの見込みでも買わない（減った点は補わない）。◎ が見立てでも ``AGREED_OWN_RANK`` 位以内のレースは買わない。
    線の決め方は、設計書「買うレースと買い目を決める」08 の 2。

    例: ◎5（見立て 4位）・○3 ▲8 △11 △2・注 6 13 で、単勝 20倍以上が 13 だけなら、7頭から選ぶ3頭の組のうち 5 か 3 と 13 を含み、割安さ 1.3 以上の組。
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
        bargain = ComboBargain.of(forecast, marks.dangers)
        if bargain is None or bargain.field < MIN_FIELD:
            return cls(reason=f"3連複は{BIG_UPSET}の見込みだが、{MIN_FIELD}頭以上で見立てと単勝オッズがそろうレースだけ買う")
        rank = own_win_rank(forecast).get(marks.top)
        if rank is not None and rank <= AGREED_OWN_RANK:
            return cls(own_rank=rank, reason=f"3連複は{BIG_UPSET}の見込みだが、◎ が見立てでも {rank}位のレースは、{BIG_UPSET}の買い目を買わない")
        partners = [number for number in dict.fromkeys((*marks.mates, *marks.notes)) if number != marks.top]
        trios = [trio for trio in combinations(sorted((marks.top, *partners)), 3) if {marks.top, marks.mates[0]} & set(trio)]
        bargains = [trio for trio in trios if bargain.ratio(trio) >= TRIO_LINE]
        if not bargains:
            return cls(own_rank=rank, reason=f"3連複は{BIG_UPSET}の見込みだが、{TRIO}の割安な組が無い")
        odds = win_odds(forecast)
        picked = tuple(trio for trio in bargains if any(is_longshot(odds.get(number)) for number in trio))
        if not picked:
            return cls(own_rank=rank, reason=f"3連複は{BIG_UPSET}の見込みだが、割安な組に大穴（{LONGSHOT_ODDS_WORDS}の馬）が入らない")
        return cls(TRIO, picked, rank)

    @property
    def why(self) -> str:
        """買い方の理由（通知の買い目の行のかっこの中）。買わなければ空。"""
        if not self.combos:
            return ""
        rank = f"見立て {self.own_rank}位" if self.own_rank is not None else "見立てなし"
        return f"3連複は{BIG_UPSET}の見込み。◎ は{rank}なので、◎か○を含む印の組のうち、大穴（{LONGSHOT_ODDS_WORDS}）が入る組（割安さ {TRIO_LINE} 未満の組は除く）"
