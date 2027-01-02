"""レースを、先に決めた切り口の区分に分ける（H54。区分の境は、結果を見る前に決めた）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: 切り口 → 区分の名前（順番も決まり）。
CELLS = {
    "クラス": ("新馬", "未勝利", "1勝クラス", "2勝クラス", "3勝クラス", "オープン・重賞"),
    "頭数": ("11頭以下", "12〜15頭", "16頭以上"),
    "距離": ("1300m以下", "1400〜1600m", "1700〜2000m", "2100m以上"),
    "芝ダ": ("芝", "ダート"),
    "馬場状態": ("良", "稍重", "重", "不良"),
    "季節": ("12〜2月", "3〜5月", "6〜8月", "9〜11月"),
    "1番人気の確率": ("0.25未満", "0.25〜0.35", "0.35〜0.5", "0.5以上"),
}
_CLASS = {0.0: "新馬", 2.0: "未勝利", 3.0: "1勝クラス", 4.0: "2勝クラス", 5.0: "3勝クラス"}
_SEASON = {12: "12〜2月", 1: "12〜2月", 2: "12〜2月", 3: "3〜5月", 4: "3〜5月", 5: "3〜5月", 6: "6〜8月", 7: "6〜8月", 8: "6〜8月", 9: "9〜11月", 10: "9〜11月", 11: "9〜11月"}


def race_cells(races: pd.DataFrame) -> pd.DataFrame:
    """``races``（1行1レース。date・class_order・出走頭数・距離・芝ダ・馬場状態・top_q）に、切り口ごとの区分の列を付けて返す。"""
    out = races[["race_id", "date"]].copy()
    out["クラス"] = races["class_order"].map(_CLASS).fillna("オープン・重賞").to_numpy()
    out["頭数"] = _cut(races["出走頭数"], [11.5, 15.5], CELLS["頭数"])
    out["距離"] = _cut(races["距離"], [1350.0, 1650.0, 2050.0], CELLS["距離"])
    out["芝ダ"] = races["芝ダ"].to_numpy()
    out["馬場状態"] = races["馬場状態"].to_numpy()
    out["季節"] = races["date"].dt.month.map(_SEASON).to_numpy()
    out["1番人気の確率"] = _cut(races["top_q"], [0.25, 0.35, 0.5], CELLS["1番人気の確率"])
    return out


def _cut(values: pd.Series, edges: list[float], names: tuple[str, ...]) -> np.ndarray:
    return np.asarray(names, dtype=object)[np.searchsorted(np.asarray(edges), values.to_numpy(dtype=float), side="right")]
