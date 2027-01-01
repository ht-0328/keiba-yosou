"""通知の記録（発走前に投稿した印と買い目）を、3連単の当たりの組と比べて1行にする（指示書の (1)(2)）。"""

from __future__ import annotations

from typing import Any

from .miss_classifier import NOT_BOUGHT, OBI, SHORT_STAKE, WRONG_ORDER
from .obi_rules import OBI_YEN, RACE_BUDGET_YEN, UNIT_YEN

_TRIFECTA = "3連単"
#: 印の付いた馬に数えない印（無印と、消した馬）。
_NO_MARK = ("－", "消")
#: 組番の1頭ぶんの桁数。
_DIGITS = 2
#: 通知の分類の名前（指示書の分け方。印で分けるので、買い方の比べの分類とは2つだけ名前が違う）。
MISSING_MARK = "上位3頭の印不足（印の無い馬か消した馬が3着以内に来た）"
MARKED_BUT_MISSING = "組み合わせ漏れ（1〜3着は全部 印の馬だが、この3頭の組を買っていない）"
NOTICE_CATEGORIES = (NOT_BOUGHT, MISSING_MARK, MARKED_BUT_MISSING, WRONG_ORDER, SHORT_STAKE, OBI)


class NoticeTickets:
    """``row`` は、通知の記録1件と、そのレースの3連単の当たりの組（組番）と払戻（100円あたり）から、突合の1行を返す。

    - 分類は、3連単の買い目と印で決める。3連単の買い目が無いレースは「選外」。当たりの組を買っていれば「帯に届いた」か「配分不足」、
      同じ3頭の別の並びを買っていれば「着順違い」。どれでもなければ、1〜3着が全部 印の馬（◎○▲△☆注）なら「組み合わせ漏れ」、
      印の無い馬か消した馬がいれば「上位3頭の印不足」。
    - 「上位3頭が全部 印の馬」は、買い目があったかどうかに関係なく、印が1〜3着を全部拾えていたか。
    - 「帯に届きえた」は、1レースの上限を当たりの組に全部置けば 100万円に届く払戻（100倍以上）だったか。
    """

    def row(self, notice: dict[str, Any], winner: str, yen: int) -> dict[str, Any]:
        decision = notice["判断"]
        tickets = [ticket for ticket in decision.get("買い目", []) if ticket["券種"] == _TRIFECTA]
        top3 = self._horses(winner)
        marks = {int(number): mark for number, mark in decision["印"].items()}
        marked = all(marks.get(number, "－") not in _NO_MARK for number in top3)
        return {
            "rid": notice["rid"], "型": decision["型"], "投資": sum(int(ticket["金額"]) for ticket in decision.get("買い目", [])),
            "3連単の点数": len(tickets), "3連単の投資": sum(int(ticket["金額"]) for ticket in tickets),
            "3連単の払戻（100円あたり）": yen, "帯に届きえた": yen * RACE_BUDGET_YEN // UNIT_YEN >= OBI_YEN, "百万馬券": yen >= OBI_YEN,
            "1〜3着の印": "".join(marks.get(number, "－") for number in top3),
            "上位3頭が全部 印の馬": marked,
            "分類": self._category(tickets, winner, yen, marked),
        }

    def _category(self, tickets: list[dict[str, Any]], winner: str, yen: int, marked: bool) -> str:
        if not tickets:
            return NOT_BOUGHT
        hit = [ticket for ticket in tickets if ticket["組番"] == winner]
        if hit:
            return OBI if sum(int(ticket["金額"]) for ticket in hit) * yen // UNIT_YEN >= OBI_YEN else SHORT_STAKE
        top3 = sorted(self._horses(winner))
        if any(sorted(self._horses(ticket["組番"])) == top3 for ticket in tickets):
            return WRONG_ORDER
        return MARKED_BUT_MISSING if marked else MISSING_MARK

    @staticmethod
    def _horses(combo: str) -> list[int]:
        return [int(combo[at:at + _DIGITS]) for at in range(0, len(combo), _DIGITS)]
