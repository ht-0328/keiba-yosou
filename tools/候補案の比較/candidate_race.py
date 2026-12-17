"""候補案を比べる1レース: 通知の記録と、そのレースの結果。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Protocol

from 発走前の通知.notice_record import NoticeRecord


class Payouts(Protocol):
    """1点の払戻を引くもの（``その日の結果.DayPayouts``）。"""

    def yen(self, race_id: str, ticket_type: str, combo: str) -> int | None: ...


@dataclass(frozen=True)
class CandidateRace:
    """``record`` は投稿できた通知の記録（今の決まりの判断と、同じ入力で作った候補案）、``placed`` は 1〜3着の馬番、
    ``not_ran`` は出走しなかった馬（出走取消・発走除外・競走除外）、``payouts`` は払戻。

    ``settle`` は買う点の並び（券種, 組番, 金額）を精算して（投資, 払戻, 返還）を返す。出走しなかった馬を含む点は返還として分け、
    投資にも払戻にも入れない。払戻を引けない券種の点は、投資に入れて払戻 0。
    """

    record: NoticeRecord
    placed: frozenset[int]
    not_ran: frozenset[int]
    payouts: Payouts

    @property
    def day(self) -> date:
        return self.record.made_at.date()

    @property
    def rid(self) -> str:
        return self.record.rid

    def candidate(self, name: str) -> dict[str, Any] | None:
        """候補案 ``name`` の記録（作れなかった候補案と、記録の無いレースは None）。"""
        made = (self.record.candidates or {}).get(name)
        return made if isinstance(made, dict) and "案" in made else None

    def horses(self) -> list[dict[str, Any]]:
        """通知のときの全頭の値（``DecisionInputs`` の ``馬``）。記録に無ければ空。"""
        return list((self.record.inputs or {}).get("馬") or [])

    def settle(self, stakes: list[tuple[str, str, int]]) -> tuple[int, int, int]:
        stake = back = refund = 0
        for ticket_type, combo, yen in stakes:
            if self._has_not_ran(combo):
                refund += yen
                continue
            stake += yen
            back += yen * (self.payouts.yen(self.rid, ticket_type, combo) or 0) // 100
        return stake, back, refund

    def _has_not_ran(self, combo: str) -> bool:
        return any(int(combo[index:index + 2]) in self.not_ran for index in range(0, len(combo), 2))
