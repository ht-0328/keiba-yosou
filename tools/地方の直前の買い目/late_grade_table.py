"""レースを期待度（線への近さの S・A・B・C）で分けて、軸の馬の単勝の成績を表にする。"""

from __future__ import annotations

import pandas as pd

from 共通.render import Table

from yosou.shared.race_grade import GRADES, LocalExpectationScale

from .late_columns import HORSE_NO, RACE_DATE, RACE_ID
from .late_flow import LateFlow

#: 表の列。
HEADERS: tuple[str, ...] = ("期間", "期待度", "レース数", "割合", "単勝の的中率", "単勝の回収率")
STAKE = 100
_RATIO, _PAYOUT, _GRADE = "ratio", "payout", "grade"


class LateGradeTable:
    """``scored`` は2つのモデルの値と、同じオッズの馬が来た率の付いた表（1頭1行。``LateWalkForward.run``）、``wins`` は単勝の払戻（``race_id``・``horse_no``・``payout``）。
    レースごとに、軸の馬（1番人気と 消 を除いた、買う馬らしさ1位。``LateFlow.closest``）の線への近さを期待度にして、その馬の単勝を 100円買ったときの
    成績を 全体・年 ごとに並べる。払戻の表に無いレース（結果がまだ無い・中止）は数えない。"""

    def __init__(self, flow: LateFlow | None = None, scale: LocalExpectationScale | None = None) -> None:
        self._flow = flow or LateFlow()
        self._scale = scale or LocalExpectationScale()

    def races(self, scored: pd.DataFrame, wins: pd.DataFrame) -> pd.DataFrame:
        """1レース1行: 軸の馬・線への近さ・期待度・その馬の単勝の払戻（外れは 0）。"""
        closest = pd.DataFrame([self._closest(str(rid), race) for rid, race in scored.groupby(scored[RACE_ID].astype(str), sort=True)],
                               columns=[RACE_ID, RACE_DATE, HORSE_NO, _RATIO]).dropna(subset=[HORSE_NO]).astype({HORSE_NO: int})
        paid = wins.assign(**{RACE_ID: wins[RACE_ID].astype(str)})
        settled = closest[closest[RACE_ID].isin(set(paid[RACE_ID]))]
        merged = settled.merge(paid.groupby([RACE_ID, HORSE_NO], as_index=False)[_PAYOUT].sum(), on=[RACE_ID, HORSE_NO], how="left")
        return merged.assign(**{_PAYOUT: merged[_PAYOUT].fillna(0.0), _GRADE: merged[_RATIO].map(self._scale.of)})

    def _closest(self, rid: str, race: pd.DataFrame) -> tuple:
        """（レースID, 開催日, 軸の馬番, 線への近さ）。軸がいなければ馬番は欠損。"""
        found = self._flow.closest(race)
        return (rid, race[RACE_DATE].iloc[0], *(found or (None, None)))

    def table(self, scored: pd.DataFrame, wins: pd.DataFrame, title: str, note: str = "") -> Table:
        races = self.races(scored, wins)
        periods = [("全体", races)] + [(f"{year}年", part) for year, part in races.groupby(pd.to_datetime(races[RACE_DATE]).dt.year)]
        rows = [self._row(label, grade, part[part[_GRADE] == grade], len(part)) for label, part in periods for grade in GRADES]
        return Table(list(HEADERS), rows, title=title, note=note)

    @staticmethod
    def _row(label: str, grade: str, part: pd.DataFrame, total: int) -> list:
        if part.empty:
            return [label, grade, 0, "—", "—", "—"]
        return [label, grade, len(part), f"{len(part) / total:.1%}", f"{(part[_PAYOUT] > 0).mean():.1%}",
                f"{part[_PAYOUT].sum() / (STAKE * len(part)):.1%}"]
