"""同じ出走の記録から作った出走ごとのレーティングを、同じプロセスの中で使い回す。"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable

import pandas as pd

#: とっておく数。発走前の通知の1レースでは、予想本体と直前の買い目（2つの時点）が同じ記録で3回作るので、1つあれば足りる。
#: 学習や過去のレースの確かめで記録がレースごとに違っても、とっておく数が増えないように小さくする。
MAX_ENTRIES = 2


class PerRunRatingMemo:
    """``runs``（全出走の記録）の中身の指紋が同じなら、前に作った表の写しを返す。違えば ``build`` で作ってとっておく。

    レーティングの履歴は過去の全出走を開催日の順にたどるので、1回 4 秒ほどかかる（地方）。発走前の通知の1つのプロセスでは、
    予想本体と直前の買い目が同じ記録から3回作っていた。作り方は ``runs`` だけで決まる（ほかの入力が無い）ので、
    中身が同じなら結果も同じになる。指紋は行の値と index と列の名前から作る（0.3 秒ほど）。
    """

    def __init__(self, max_entries: int = MAX_ENTRIES) -> None:
        self._max_entries = max_entries
        self._tables: OrderedDict[tuple[int, tuple[str, ...], int], pd.DataFrame] = OrderedDict()

    def get(self, runs: pd.DataFrame, build: Callable[[pd.DataFrame], pd.DataFrame]) -> pd.DataFrame:
        key = (len(runs), tuple(map(str, runs.columns)), int(pd.util.hash_pandas_object(runs, index=True).sum()))
        if key not in self._tables:
            self._tables[key] = build(runs)
            self._forget_old()
        self._tables.move_to_end(key)
        return self._tables[key].copy()

    def _forget_old(self) -> None:
        while len(self._tables) > self._max_entries:
            self._tables.popitem(last=False)
