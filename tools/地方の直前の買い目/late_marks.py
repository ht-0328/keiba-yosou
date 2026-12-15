"""1レースの印（馬番 → 印）と、印の理由、印を決めた確率（3着以内・勝つ）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

#: 印の字（発走前の通知の印の並び ``今週の予想.mark_rule.MARK_ORDER`` と同じ字）。
TOP_MARK = "◎"
SECOND_MARK = "○"
THIRD_MARK = "▲"
FOURTH_MARK = "△"
STAR_MARK = "☆"
NOTE_MARK = "注"
OUT_MARK = "消"


@dataclass(frozen=True)
class LateMarks:
    """``marks`` は 馬番 → 印（無印の馬は入らない）。``reasons`` は 馬番 → その印が付いた理由（◎・☆・注・消 の馬）。
    ``top3`` と ``win`` は 馬番 → 印を決めるのに使った、当日の予想の 3着以内の確率と勝つ確率（全頭。通知の表の確率と期待値をこの値にして、
    印の並びと食い違わないようにする）。"""

    marks: dict[int, str] = field(default_factory=dict)
    reasons: dict[int, str] = field(default_factory=dict)
    top3: dict[int, float] = field(default_factory=dict)
    win: dict[int, float] = field(default_factory=dict)

    def horses(self, mark: str) -> list[int]:
        """その印の馬番（付けた順）。"""
        return [no for no, given in self.marks.items() if given == mark]

    def to_dict(self) -> dict[str, Any]:
        return {"印": {str(no): mark for no, mark in self.marks.items()}, "印の理由": {str(no): reason for no, reason in self.reasons.items()},
                "3着以内の確率": {str(no): probability for no, probability in self.top3.items()},
                "勝つ確率": {str(no): probability for no, probability in self.win.items()}}

    @classmethod
    def from_dict(cls, body: dict[str, Any]) -> LateMarks:
        return cls({int(no): str(mark) for no, mark in body.get("印", {}).items()},
                   {int(no): str(reason) for no, reason in body.get("印の理由", {}).items()},
                   {int(no): float(probability) for no, probability in body.get("3着以内の確率", {}).items()},
                   {int(no): float(probability) for no, probability in body.get("勝つ確率", {}).items()})
