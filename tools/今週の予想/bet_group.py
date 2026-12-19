"""買い方1つぶんの買い目（◎ の買い目・☆ の買い目・大荒れの買い目・超荒れの買い目・重賞の買い目）。"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby

from 今週の予想.bet_row import BetRow

#: 1文の書き方で、券種と形をつなぐ字。
_JOIN = " ／ "


@dataclass(frozen=True)
class BetGroup:
    """``name`` は買い方の名前（例 ``◎ の買い目``）、``tickets`` は精算に使う点（券種の名前, 組番, 金額）、``rows`` は通知に並べる行
    （券種と形ごとに1行）、``why`` はこの買い方を買う理由（例 ``◎ の期待値 1.31``）。

    通知は ``name``・``total``・``note`` と ``rows`` を表の形で出す。通知の記録と全頭の予想根拠は ``text()`` の1文で持つ。
    """

    name: str
    tickets: tuple[tuple[str, str, int], ...]
    rows: tuple[BetRow, ...]
    why: str

    @property
    def points(self) -> int:
        return len(self.tickets)

    @property
    def yen(self) -> int:
        return sum(yen for _, _, yen in self.tickets)

    @property
    def total(self) -> str:
        """点数と金額の言い方（例 ``26点 6,000円``）。"""
        return f"{self.points}点 {self.yen:,}円"

    @property
    def note(self) -> str:
        """名前の下に添える理由。理由が名前から始まるとき（``重賞の買い目。組の期待値 …``）は、名前を繰り返さない。"""
        return self.why.removeprefix(f"{self.name}。")

    def text(self) -> str:
        """1文の書き方。同じ券種の形が2つ以上なら、形ごとに点数を添える。

        例: ``単勝 5 1,000円 ／ 複勝 5 1,000円 ／ 馬単 1着流し 5 → 2・3・8・11 各 500円（6点 4,000円。◎ の期待値 1.31）``。
        """
        kinds = []
        for ticket_type, same_type in groupby(self.rows, key=lambda row: row.ticket_type):
            rows = list(same_type)
            shape = rows[0].shape if len(rows) == 1 else _JOIN.join(f"{row.shape}（{row.points}点）" for row in rows)
            kinds.append(f"{ticket_type} {shape} {rows[0].amount}")
        return f"{_JOIN.join(kinds)}（{self.total}。{self.why}）"
