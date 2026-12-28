"""交流重賞の1レースについて、発走前に発表される速報（出走取消・馬体重・馬場状態・騎手変更）を、地方の元DB から読む。

出馬表の行（entries.parquet）には、当日の馬体重・馬場状態・取消・騎手変更が入っていない。通知が発走前に取り込んだ速報の表から読む。
どれも発走前に発表される値で、結果の列ではない。元DB は読み取り専用で、読む間だけ開く。開けないときは、速報なしで続ける（理由を残す）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import duckdb
import pandas as pd

import base
from yosou.shared.repository.announced_going_repository import AnnouncedGoingRepository
from yosou.shared.repository.announced_weight_repository import AnnouncedWeightRepository
from yosou.shared.repository.scratch_repository import ScratchRepository

#: 騎手変更の表（jc）は、開催回が 00 で入っている（レースの鍵がそろわない）ので、開催日・競馬場・レース番号で探す。値は変更のあとの騎手と負担重量。
JOCKEY_SQL = """
SELECT TRY_CAST("馬番" AS INTEGER) AS horse_no, trim("騎手コード") AS jockey_code, TRY_CAST("負担重量" AS INTEGER) / 10.0 AS carried
FROM jc WHERE "開催年" = ? AND "開催月日" = ? AND "競馬場コード" = ? AND "レース番号" = ?
ORDER BY "発表月日時分"
"""
JOCKEY_COLUMNS = ["horse_no", "jockey_code", "carried"]
WEIGHT_COLUMNS = ["horse_no", "body_weight", "weight_change"]


@dataclass(frozen=True)
class News:
    scratched: tuple[int, ...] = ()                                                              # 出走しなくなった馬の馬番
    weights: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=WEIGHT_COLUMNS))  # 発表された馬体重と増減
    going: str | None = None                                                                     # 発表された馬場状態（1 良〜4 不良）
    jockeys: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=JOCKEY_COLUMNS))  # 騎手変更（発表の順）
    problem: str = ""                                                                            # 読めなかった理由（読めたら空）


def jockey_changes(con: duckdb.DuckDBPyConnection, race_id: str) -> pd.DataFrame:
    """騎手変更の行。表が無い DB では空。"""
    try:
        return con.execute(JOCKEY_SQL, [race_id[:4], race_id[4:8], race_id[8:10], race_id[14:16]]).df()
    except duckdb.CatalogException:
        return pd.DataFrame(columns=JOCKEY_COLUMNS)


def read(race_id: str) -> News:
    """そのレースの速報。元DB を開けないか、読めなければ、空の速報に理由を付けて返す。"""
    try:
        con = duckdb.connect(str(base.NV_COPY), read_only=True)
    except duckdb.Error as error:
        return News(problem=f"元DB を開けない: {type(error).__name__}")
    try:
        return News(tuple(ScratchRepository(con).read(race_id)), AnnouncedWeightRepository(con).read(race_id), AnnouncedGoingRepository(con).read(race_id), jockey_changes(con, race_id))
    except duckdb.Error as error:
        return News(problem=f"速報を読めない: {type(error).__name__}: {error}")
    finally:
        con.close()
