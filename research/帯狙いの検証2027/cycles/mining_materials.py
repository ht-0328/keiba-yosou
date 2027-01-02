"""JRA-VAN のマイニング予想（タイム型・対戦型）から作る材料。値は直前予想（馬体重の発表のあと）の時点のもので、そのレースの結果を含まない。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..analysis.paths import CACHE
from .research_period import check_research_dates

SOURCE = CACHE / "研究用の元データ" / "マイニング予想.parquet"
#: 材料の列の名前。
COLUMNS = ["マイニング_タイムの順位", "マイニング_タイムの最良との差", "マイニング_タイムの偏差", "マイニング_誤差の幅", "マイニング_早い側の誤差", "マイニング_早い側で見た順位",
           "マイニング_対戦の順位", "マイニング_対戦の最良との差", "マイニング_対戦の偏差", "マイニング_順位の食い違い"]
_KEYS = ["race_id", "no"]


def mining_materials(horses: pd.DataFrame, source: pd.DataFrame | None = None) -> pd.DataFrame:
    """``horses``（race_id・date・no）と同じ行の並びで、``COLUMNS`` を付けた表を返す。予想の無い馬は欠損値。"""
    raw = pd.read_parquet(SOURCE) if source is None else source
    table = raw.assign(no=raw["horse_no"].astype(int), seconds=_seconds(raw["dm_time"]), plus=raw["dm_plus"] / 100.0, minus=raw["dm_minus"] / 100.0,
                       score=raw["tm_score"].astype(float))
    race = table.groupby("race_id", sort=False)
    early = table["seconds"] - table["plus"]
    made = pd.DataFrame({
        "race_id": table["race_id"], "no": table["no"],
        COLUMNS[0]: race["seconds"].rank(method="average"),
        COLUMNS[1]: table["seconds"] - race["seconds"].transform("min"),
        COLUMNS[2]: _deviation(table["seconds"], table["race_id"]),
        COLUMNS[3]: table["plus"] + table["minus"],
        COLUMNS[4]: table["plus"],
        COLUMNS[5]: early.groupby(table["race_id"], sort=False).rank(method="average"),
        COLUMNS[6]: race["score"].rank(method="average", ascending=False),
        COLUMNS[7]: race["score"].transform("max") - table["score"],
        COLUMNS[8]: _deviation(table["score"], table["race_id"]),
    })
    made[COLUMNS[9]] = made[COLUMNS[0]] - made[COLUMNS[6]]
    out = horses[["race_id", "date", "no"]].merge(made, on=_KEYS, how="left")
    if len(out) != len(horses):
        raise ValueError("マイニング予想の表に、同じ馬の行が2つある")
    check_research_dates(out["date"], "マイニング予想の材料")
    return out


def _seconds(value: pd.Series) -> pd.Series:
    """「分・秒・1/100秒」の形（例 13945 = 1分39秒45）を秒にする。0 は予想なし。"""
    number = value.where(value > 0).astype(float)
    return np.floor(number / 10000.0) * 60.0 + (number % 10000.0) / 100.0


def _deviation(value: pd.Series, race_id: pd.Series) -> pd.Series:
    """レースの中の平均との差を、レースの中の散らばりで割ったもの（散らばりが 0 のレースは欠損値）。"""
    group = value.groupby(race_id, sort=False)
    spread = group.transform("std")
    return (value - group.transform("mean")) / spread.where(spread > 0)
