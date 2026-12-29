"""届いていた発表の断面から、馬ごとの複勝オッズの低い方を読む（通知の全頭の表の「複勝の期待値」の列のため。判断には使わない）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

import live_places  # noqa: F401
import base  # noqa: F401  前の研究の部品（raw_odds）の置き場を、検索の順番に足す
import raw_odds


def lows(raw: bytes | None) -> dict[int, float]:
    """馬番 → 複勝オッズの低い方。発表が届いていなければ空。オッズの無い馬（取消など）は入れない。"""
    if raw is None:
        return {}
    values = raw_odds.parse_o1(pd.Series([raw]))["place_low"][0]
    return {number: float(value) for number, value in enumerate(values, start=1) if np.isfinite(value)}
