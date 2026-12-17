"""モデルの組ごとの判断（軸・型・線までの差・見送りの理由）を出して、そろったかを記録の形にする。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

import pandas as pd

from .late_flow import LateFlow
from .late_judgment import LateJudgment
from .market_scale import MarketScale

#: 基準（通知の買い目を決めた、今のモデルの数本の平均）の名前。
BASE_NAME = "基準（今のモデルの平均）"


class Scorer(Protocol):
    """特徴量の表に、買う馬らしさと戻りの見込みの列を足すもの（``LateModels``）。"""

    def score(self, features: pd.DataFrame) -> pd.DataFrame: ...


class LateSeedJudgments:
    """2つのモデルは乱数の種で少しずつ違うものになり、線のすぐ近くのレースは、種が違うと勝負と見送りが入れ替わる。
    ``of`` は、基準（通知の買い目を決めたモデル）と、比べるモデルの組（``checks``。名前とモデル。今のモデルを1本ずつに分けたものと、
    別の種で学んだ組）のそれぞれで、同じ特徴量から同じ流れ（``LateFlow.judge``）で判断を出す。買い目は基準のものだけで、ここでは変えない。
    ``そろった`` は、全部の組が基準と同じ型で、同じ軸のとき。比べる組が無ければ None（記録しない）。
    """

    def __init__(self, flow: LateFlow, scale: MarketScale, checks: Sequence[tuple[str, Scorer]] = ()) -> None:
        self._flow = flow
        self._scale = scale
        self._checks = tuple(checks)

    def of(self, features: pd.DataFrame, base: LateJudgment | None) -> dict[str, Any] | None:
        if not self._checks:
            return None
        judged = [(name, self._flow.judge(self._scale.attach(model.score(features)))) for name, model in self._checks]
        same = all(self._same(base, judgment) for _, judgment in judged)
        return {"基準": None if base is None else base.to_dict(BASE_NAME),
                "組": [{"名前": name, "軸": None, "型": None} if judgment is None else judgment.to_dict(name) for name, judgment in judged],
                "そろった": same, "勝負と見た組の数": sum(1 for _, judgment in judged if judgment is not None and judgment.battle),
                "組の数": len(judged)}

    @staticmethod
    def _same(base: LateJudgment | None, other: LateJudgment | None) -> bool:
        if base is None or other is None:
            return base is None and other is None
        return base.kind == other.kind and base.head_no == other.head_no
