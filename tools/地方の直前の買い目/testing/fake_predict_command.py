"""テスト用の偽の予想モデルの入口: 予想はせず、どの入口がどの引数で呼ばれたかを覚えて、決めた表を返す。"""

from __future__ import annotations

import argparse

import pandas as pd


class FakePredictCommand:
    """``with_pools`` は ``prediction``（券種のオッズがあれば使う、ふつうの予測）が返す表、``pool_free`` は ``pool_free_prediction``
    （券種のオッズを使わない予測）が返す表。``calls`` は（呼ばれた入口の名前, 渡された引数）を呼ばれた順に持つ。"""

    def __init__(self, with_pools: pd.DataFrame, pool_free: pd.DataFrame) -> None:
        self._with_pools = with_pools
        self._pool_free = pool_free
        self.calls: list[tuple[str, argparse.Namespace]] = []

    def prediction(self, con: object, args: argparse.Namespace) -> pd.DataFrame:
        self.calls.append(("prediction", args))
        return self._with_pools.copy()

    def pool_free_prediction(self, con: object, args: argparse.Namespace) -> pd.DataFrame:
        self.calls.append(("pool_free_prediction", args))
        return self._pool_free.copy()
