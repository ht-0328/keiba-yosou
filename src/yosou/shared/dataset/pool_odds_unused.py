"""券種のオッズがあっても、無いものとして扱う。"""

from __future__ import annotations

from ..feature.feature_catalog import POOL_SUPPORT_NAMES
from .pool_availability import PoolAvailability
from .prediction_data import PredictionData


class PoolOddsUnused(PoolAvailability):
    """予測用データに N（券種ごとのオッズから見た支持）の列があれば、値が入っていても「券種のオッズが無い」と答える。

    ``PredictionWorkflow`` に ``PoolAvailability`` の代わりに渡すと、当日の予測は、券種のオッズを取り込んだレースでも N を使わないモデルになる。
    券種のオッズを消した元DB の写しで作った予測（N を使わないモデルの確率）を学んだ道具が、当てるときも同じモデルの確率を受け取るために使う
    （道具「地方の直前の買い目」）。N を使わない時点（出馬表・前日）の予測用データは、``PoolAvailability`` と同じく「ある」とする。
    """

    def missing(self, data: PredictionData) -> bool:
        return any(name in data.features.columns for name in POOL_SUPPORT_NAMES)
