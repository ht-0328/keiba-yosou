"""1レースの判断のまとめ: 軸の馬・型・2つの値と線までの差・見送りの理由。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LateJudgment:
    """印と買い目を決める流れ（``LateFlow``）が、1組のモデルの値で出した判断。モデルの組ごとの判断を比べるのに使う（買い目は持たない）。
    ``likeness_gap``・``payback_gap`` は、軸の馬の 買う馬らしさ・戻りの見込み から、それぞれの線を引いた値（0 以上なら線以上）。
    ``battle`` は勝負のレースと見たか、``reason`` は見送りの理由（勝負なら空）。"""

    head_no: int
    kind: str
    likeness: float
    payback: float
    likeness_gap: float
    payback_gap: float
    reason: str = ""
    battle: bool = False

    def to_dict(self, name: str) -> dict[str, Any]:
        return {"名前": name, "軸": self.head_no, "型": self.kind, "買う馬らしさ": round(self.likeness, 4), "戻りの見込み": round(self.payback, 4),
                "買う馬らしさの線までの差": round(self.likeness_gap, 4), "戻りの見込みの線までの差": round(self.payback_gap, 4),
                "見送りの理由": self.reason}
