"""期間のレースの、確定の着順と払戻。"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date
from pathlib import Path
from typing import Any

from 共通 import db
from その日の結果.day_finishes import DayFinishes
from その日の結果.day_payouts import DayPayouts
from その日の結果.race_result import RaceResult, Settled
from 発走前の通知.race_styles import RaceStyles

#: ◎ を 1点 買うときの金額。
POINT_YEN = 100


class PeriodOutcome:
    """予想（予想の JSON）を、確定の着順と払戻で精算する。精算の中身は、道具「その日の結果」の部品（``RaceResult``）と同じ。

    ``read`` で開催日ぶんの着順と払戻を1回だけ読む。どの状態の予想も、同じ確定の払戻で精算する
    （確定のオッズで選んだ買い目は、実際には買えない。「確かめの上での成績」として、通知のときに選んだ買い目と並べる）。
    """

    def __init__(self, finishes: dict[str, list[tuple[int, int]]], payouts: DayPayouts, styles: RaceStyles) -> None:
        self._finishes = finishes
        self._payouts = payouts
        self._styles = styles

    @classmethod
    def read(cls, days: Iterable[date], db_path: Path | None = None) -> PeriodOutcome:
        finishes: dict[str, list[tuple[int, int]]] = {}
        payouts = DayPayouts()
        with db.open_db(db_path) as con:
            for day in sorted(set(days)):
                finishes.update(DayFinishes().read(con, day))
                payouts.read(con, day)
        return cls(finishes, payouts, RaceStyles(db_path))

    def result(self, forecast: dict[str, Any]) -> RaceResult:
        """そのレースの結果（◎ の着順・買い方ごとの精算）。"""
        rid = str(forecast["rid"])
        return RaceResult.rejudged(forecast, self._finishes.get(rid, []), self._payouts, self._styles.read(rid))

    def flat(self, rid: str, ticket_type: str, horse_no: int | None) -> Settled:
        """その馬の単勝か複勝を 1点 買ったときの精算。馬が無ければ買わない。"""
        if horse_no is None:
            return Settled()
        paid = self._payouts.yen(rid, ticket_type, f"{horse_no:02d}") or 0
        return Settled(POINT_YEN, paid * POINT_YEN // 100)
