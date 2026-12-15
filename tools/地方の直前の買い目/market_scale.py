"""「同じオッズの馬が実際に 3着以内に来た率」の物差し。単勝オッズからの計算値を、学習用の表で実際に来た率に合わせ直す。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from .harville_top3 import HarvilleTop3
from .late_columns import MARKET_TOP3, ODDS_NOW, PLACED, RACE_ID

#: 頭数の組の上の端（8頭以下・9〜10頭・11〜12頭・13頭以上）。頭数で計算値の癖が変わるので、組ごとに合わせる。
FIELD_EDGES: tuple[int, ...] = (8, 10, 12)
_RAW = "_raw_top3"


class MarketScale:
    """``curves`` は 頭数の組の番号 → （計算値の並び, 実際に来た率の並び）。計算値が大きいほど来た率が下がらない折れ線で、間はまっすぐつなぐ。
    組の折れ線が無ければ（学んだ表にその頭数のレースが無かった）、計算値をそのまま返す。"""

    def __init__(self, curves: dict[int, tuple[tuple[float, ...], tuple[float, ...]]]) -> None:
        self._curves = curves

    @classmethod
    def fit(cls, rows: pd.DataFrame) -> MarketScale:
        """``rows`` は 1頭1行（レースID・今の単勝オッズ・3着以内か）。3着以内かの無い行は使わない。"""
        frame = cls._raw(rows).assign(**{PLACED: rows[PLACED]})
        frame = frame[frame[PLACED].notna()]
        curves = {}
        for group, part in frame.groupby("_group"):
            model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(part[_RAW], part[PLACED].astype(float))
            curves[int(group)] = (tuple(float(x) for x in model.X_thresholds_), tuple(float(y) for y in model.y_thresholds_))
        return cls(curves)

    def attach(self, rows: pd.DataFrame) -> pd.DataFrame:
        """``rows`` に ``MARKET_TOP3``（同じオッズの馬が実際に来た率）の列を足す。行は、今の単勝オッズのある馬だけにしておく。"""
        frame = self._raw(rows)
        scaled = frame[_RAW].to_numpy(dtype=float).copy()
        for group, (xs, ys) in self._curves.items():
            chosen = (frame["_group"] == group).to_numpy()
            scaled[chosen] = np.interp(scaled[chosen], xs, ys)
        return rows.assign(**{MARKET_TOP3: scaled})

    def to_dict(self) -> dict[str, Any]:
        return {"頭数の組の上の端": list(FIELD_EDGES),
                "折れ線": {str(group): {"計算値": list(xs), "来た率": list(ys)} for group, (xs, ys) in sorted(self._curves.items())}}

    @classmethod
    def from_dict(cls, body: dict[str, Any]) -> MarketScale:
        if list(body.get("頭数の組の上の端", [])) != list(FIELD_EDGES):
            raise ValueError("物差しの頭数の組が今の決まりと違います。tools/地方の直前の買い目/fit.py で作り直してください")
        return cls({int(group): (tuple(curve["計算値"]), tuple(curve["来た率"])) for group, curve in body["折れ線"].items()})

    @staticmethod
    def _raw(rows: pd.DataFrame) -> pd.DataFrame:
        """行ごとの、単勝オッズからの 3着以内の計算値（``HarvilleTop3``）と、頭数の組の番号。頭数は、渡した行のレースごとの数。"""
        harville = HarvilleTop3()
        inverse = 1.0 / rows[ODDS_NOW].astype(float)
        races = rows[RACE_ID].astype(str)
        share = inverse / inverse.groupby(races).transform("sum")
        raw = share.groupby(races).transform(lambda part: harville.of(part.to_numpy()))
        field = races.groupby(races).transform("size")
        return pd.DataFrame({_RAW: raw, "_group": np.searchsorted(FIELD_EDGES, field.to_numpy(), side="left")}, index=rows.index)
