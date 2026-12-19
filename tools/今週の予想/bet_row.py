"""買い方の中の1行: 1つの券種を、1つの形（流し・フォーメーション・ボックス。単勝・複勝は馬番）で買う分。"""

from __future__ import annotations

from dataclasses import dataclass

#: 馬番1つを買う券種（1点なので、金額に「各」を付けない）。
_SINGLE_HORSE = frozenset({"単勝", "複勝"})


@dataclass(frozen=True)
class BetRow:
    """``shape`` は投票の画面でそのまま選べる形の書き方（``BetShape.text``）、``points`` はその形で買う点数、``yen`` は1点の金額。

    例: ``BetRow("馬単", "1着流し 5 → 2・3・8・11", 4, 500)``。
    """

    ticket_type: str
    shape: str
    points: int
    yen: int

    @property
    def amount(self) -> str:
        """金額の書き方（``1,000円``。組で買う券種は ``各 500円``）。"""
        return f"{self.yen:,}円" if self.ticket_type in _SINGLE_HORSE else f"各 {self.yen:,}円"
