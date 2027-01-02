"""テスト用の、全券種の払戻を引く偽の部品。"""

from __future__ import annotations


class FakeDayPayouts:
    """``DayPayouts.yen`` と同じ形。``yen_by_ticket`` は（rid, 券種, 組番）→ 100円あたりの払戻。無い組は外れ（0）、知らない券種は None。"""

    def __init__(self, yen_by_ticket: dict[tuple[str, str, str], int], known: tuple[str, ...] = ("単勝", "複勝", "馬連", "馬単", "ワイド", "3連複", "3連単")) -> None:
        self._yen = yen_by_ticket
        self._known = known

    def yen(self, race_id: str, ticket_type: str, combo: str) -> int | None:
        if ticket_type not in self._known:
            return None
        return self._yen.get((race_id, ticket_type, combo), 0)
