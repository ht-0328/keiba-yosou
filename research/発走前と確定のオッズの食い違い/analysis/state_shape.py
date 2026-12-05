"""1つのオッズの状態の予想の様子を、1行にまとめる。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .forecast_view import VALUE_LINE, ForecastView

#: 期待度の並び。
GRADES: tuple[str, ...] = ("S", "A", "B", "C", "見送り")


class StateShape:
    """``row`` は、1つの状態の予想の並びを、表の1行（辞書）にする。

    「1着の確率と市場のずれ」は、モデルの1着の確率が単勝オッズから見た勝率とどれだけ離れているか（比の対数の絶対値の平均）。
    学習のときより大きくずれる状態は、モデルが学んでいない様子の材料を受け取っている疑いがある（地方の通知で起きた形）。
    """

    def row(self, label: str, views: Sequence[ForecastView]) -> dict[str, Any]:
        values = [view.top_value() for view in views]
        return {
            "状態": label, "レース": len(views), "券種なしのモデル": sum(view.pool_free for view in views),
            "◎ の単勝オッズ（平均）": _mean([view.top_odds() for view in views], 2),
            "◎ の期待値（平均）": _mean(values, 3),
            f"◎ の期待値が {VALUE_LINE:.2f} 以上": sum(1 for value in values if value is not None and value >= VALUE_LINE),
            "1着の確率と市場のずれ": _mean([view.market_gap() for view in views], 4),
            **{f"期待度 {grade}": sum(view.grade == grade for view in views) for grade in GRADES},
        }


def _mean(values: Sequence[float | None], digits: int) -> float | None:
    """値のあるものの平均。1つも無ければ None。"""
    known = [value for value in values if value is not None]
    return round(sum(known) / len(known), digits) if known else None
