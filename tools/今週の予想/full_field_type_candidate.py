"""候補案: 型を決める数に、消 の馬の確率を配らない全頭の確率を使う。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from 今週の予想.danger_first import DangerFirst
from 今週の予想.top3_view import top3_without
from 今週の予想.typed_decision import TypedDecision
from 今週の予想.typed_forecast import TypedForecast

#: 候補案の名前（通知の記録の「候補案」の鍵）。
NAME = "型に全頭の確率を使う"
#: 案の説明。
PLAN = "消 の馬は買い目の候補から外すだけにして、型を決める数には、消 の馬の確率を残りの馬に配らない全頭の確率を使う"


class FullFieldTypeCandidate:
    """今の決まりは、消 の馬が持っていた3着以内の確率を残りの馬に配ってから、型の線（的中狙い）と比べる。消 の馬も実際には走るので、
    配ったぶんだけ残りの馬の確率が高く出る。この候補案は、消 の判定はそのままで、型の線と比べる数だけを全頭で出したままの確率にする。

    ``of`` は、同じ予想で、今の型と候補の型を並べた記録を返す（通知には出さない）。型の線は動かさない。
    ``消``・``全頭の3着以内の確率``・``配り直した3着以内の確率``（残りの馬の誤差を比べる材料）・今と候補の ``型``・``1・2番人気の合計``・
    ``1番人気``・``型が変わる``。型が変わるレースは、候補の型で印と買い目を組み直した ``候補の判断``（``TypedDecision`` の辞書。見送りで失う
    的中と、買い目の差を数える材料）も持つ。

    例: 合計 3.0 のレースで 0.60 の馬を消すと、今の決まりは残りを 1.25 倍して 1・2番人気の合計が 1.31（的中狙い）。候補は 1.05（的中狙いでない）。
    """

    def of(self, forecast: dict[str, Any], current: TypedForecast, styles: Mapping[int, str] | None = None) -> dict[str, Any]:
        danger = DangerFirst.of(forecast)
        candidate = TypedForecast.of(forecast, styles, redistribute=False)
        changed = candidate.race_type.kind != current.race_type.kind
        return {"案": PLAN, "消": list(danger.dangers),
                "全頭の3着以内の確率": _keyed(top3_without(forecast)), "配り直した3着以内の確率": _keyed(top3_without(forecast, danger.dangers)),
                "今の型": current.race_type.kind, "今の1・2番人気の合計": current.race_type.heads_rate, "今の1番人気": current.race_type.solo_rate,
                "候補の型": candidate.race_type.kind, "候補の1・2番人気の合計": candidate.race_type.heads_rate,
                "候補の1番人気": candidate.race_type.solo_rate, "型が変わる": changed,
                "候補の判断": TypedDecision.of(forecast, candidate).to_dict() if changed else None}


def _keyed(rates: dict[int, float]) -> dict[str, float]:
    """JSON に書けるように、馬番を文字にする。"""
    return {str(number): rate for number, rate in rates.items()}
