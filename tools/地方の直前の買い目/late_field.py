"""予想に使う馬の顔ぶれ: オッズの断面の馬と、出馬表の出走馬を突き合わせて、1度だけ決める。"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import pandas as pd

from .late_columns import HORSE_NO, ODDS_NOW

#: オッズの断面の表の、今の断面の時刻にその馬の違うオッズがいくつあるかの列（``OddsSnapshotRepository``。無い表は、全部 1 と見る）。
NOW_VALUES = "now_values"
#: 顔ぶれがそろわないときの理由の書き出し（材料不足。型を決めずに「なし」にする）。
SHORT = "材料不足"


@dataclass(frozen=True)
class LateField:
    """確率・人気・1〜3番人気の支持・◎ の候補は、どれもこの顔ぶれ（``horses``）と、この顔ぶれのオッズから作る。

    - ``horses``: 今の断面にオッズがあり、出馬表の出走馬でもある馬（馬番の若い順）。
    - ``scratched``: 今の断面にオッズはあるが、出馬表の出走馬にいない馬。元DB が先に取消を知っているので、取消として顔ぶれから除く（そのまま進める）。
    - ``without_odds``: 出馬表の出走馬にいるが、今の断面にオッズの無い馬。発売のあとの取消が元DB にまだ届いていないか、断面が欠けている。
      予想はその馬がいる前提で出ているので、そのまま進めない。
    - ``conflicted``: 今の断面の同じ時刻に、違うオッズが2つ以上ある馬（同じ分に2回更新されて、どちらが新しいか分からない）。
    - ``repeated``: 断面の表に行が2つ以上ある馬番。
    ``problem`` は、そのまま進められない理由（``SHORT`` で始まる文）。問題が無ければ空。

    例: 断面が 1〜8番、出走馬が 1〜7番と 9番 なら、``horses`` は 1〜7番、``scratched`` は 8番、``without_odds`` は 9番で、
    ``problem`` は「材料不足: 今の断面にオッズの無い出走馬がいる（9番）」。
    """

    horses: tuple[int, ...]
    scratched: tuple[int, ...] = ()
    without_odds: tuple[int, ...] = ()
    conflicted: tuple[int, ...] = ()
    repeated: tuple[int, ...] = ()

    @classmethod
    def of(cls, snapshot: pd.DataFrame, entries: Iterable[int]) -> LateField:
        """``snapshot`` はオッズの断面の表（``OddsSnapshotRepository.load``）、``entries`` は出馬表の出走馬の馬番（予想の表にいる馬）。"""
        priced = snapshot[snapshot[ODDS_NOW] > 0]
        numbers = priced[HORSE_NO].astype(int)
        listed = {int(no) for no in entries}
        doubled = priced[NOW_VALUES] > 1 if NOW_VALUES in priced.columns else pd.Series(False, index=priced.index)
        have = set(numbers)
        return cls(tuple(sorted(have & listed)), tuple(sorted(have - listed)), tuple(sorted(listed - have)),
                   tuple(sorted(set(numbers[doubled]) & listed)), tuple(sorted(set(numbers[numbers.duplicated()]))))

    @property
    def problem(self) -> str:
        found = [f"{label}（{'・'.join(f'{no}番' for no in numbers)}）" for label, numbers in (
            ("今の断面にオッズの無い出走馬がいる", self.without_odds), ("同じ時刻に違うオッズが2つある馬がいる", self.conflicted),
            ("断面に同じ馬番が2回ある", self.repeated)) if numbers]
        return f"{SHORT}: {'・'.join(found)}" if found else ""

    def narrowed(self, snapshot: pd.DataFrame) -> pd.DataFrame:
        """断面の表を、顔ぶれの馬の行だけにする（取消として除いた馬の行を落とす）。"""
        return snapshot[snapshot[HORSE_NO].isin(self.horses) & (snapshot[ODDS_NOW] > 0)].reset_index(drop=True)

    def to_dict(self) -> dict[str, Any]:
        return {"馬番": list(self.horses), "取消として除いた馬番": list(self.scratched), "オッズの無い出走馬": list(self.without_odds),
                "同じ時刻に違うオッズのある馬番": list(self.conflicted), "2回ある馬番": list(self.repeated)}
