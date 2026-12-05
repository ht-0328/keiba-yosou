"""発走前の通知に、型ごとの買い目とは別に添える1行: 公開ルール（全レース）の単勝。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from 今週の予想.public_rule import STAKE_YEN, WIN, PublicRule

#: 通知の行と、その日の成績の行の名前。
LABEL = "公開ルールの単勝"


@dataclass(frozen=True)
class PublicWin:
    """1レースの、公開ルール（全レース）の単勝（``PublicRule`` の全レースの段。直した ◎ の単勝を ``STAKE_YEN`` 円）を、通知の1行にする。

    - 型ごとの買い目（``TypeBets``）に同じ単勝があるレース（混戦で買うレース）は、同じ馬券を2回買わないように、その旨を出す（``duplicate``）。
    - 通知の ◎（型ごとの印）と違う馬のときは、その旨を添える。直した ◎ は期待値1位の馬なので、自信あり・荒れるのレースでは ◎ と違うことがある。
    - 当日でない予想・材料のオッズがそろわないレースは「なし」と理由。

    例: 直した ◎ が 5番・期待値 1.12 で、通知の ◎ が 3番なら「公開ルールの単勝: 5 100円（期待値 1.12。◎ 3 とは別の馬）」。
    """

    top: int | None
    value: float | None
    marked_top: int | None
    duplicate: bool
    reason: str = ""

    @classmethod
    def of(cls, forecast: dict[str, Any], marked_top: int | None, bought: tuple[tuple[str, str, int], ...]) -> PublicWin:
        """``marked_top`` は通知の ◎ の馬番、``bought`` は型ごとの買い目の点（券種の名前, 組番, 金額）。"""
        rule = PublicRule.of(forecast)
        stakes = rule.stakes_all()
        if not stakes:
            return cls(None, None, marked_top, False, rule.reason)
        ticket_type, combo, _ = stakes[0]
        return cls(rule.top, rule.value, marked_top, any(one[:2] == (ticket_type, combo) for one in bought))

    def line(self) -> str:
        """通知の1行。"""
        if self.top is None:
            return f"{LABEL}: なし（{self.reason}）"
        if self.duplicate:
            return f"{LABEL}: {self.top}（買い目の単勝と同じ馬券。重ねて買わない）"
        other = "" if self.marked_top in (None, self.top) else f"。◎ {self.marked_top} とは別の馬"
        return f"{LABEL}: {self.top} {STAKE_YEN:,}円（期待値 {self.value:.2f}{other}）"

    @property
    def yen(self) -> int:
        """型ごとの買い目に足して買う金額（足す点が無ければ 0）。"""
        return sum(yen for _, _, yen in self.extra_stakes())

    def extra_stakes(self) -> list[tuple[str, str, int]]:
        """型ごとの買い目に足して買う点（券種の名前, 組番, 金額）。出さないレースと、型ごとの買い目に同じ単勝があるレースは空。"""
        if self.top is None or self.duplicate:
            return []
        return [(WIN, f"{self.top:02d}", STAKE_YEN)]
