"""確定着順を、開催日の範囲で読む（1 SQL）。"""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import pandas as pd

from 共通 import keys


@dataclass(frozen=True)
class FinishRepository:
    """``race_id``（16桁の文字列）・``horse_no``・``finish``（確定着順）。着順の付いた馬だけ（取消・中止・まだ結果の無い馬は入らない）。
    同じ馬の行が複数あれば、データ区分・作成日の新しい行。``day_from``〜``day_to`` は YYYYMMDD（両端を含む）。"""

    con: duckdb.DuckDBPyConnection

    def load(self, day_from: str, day_to: str) -> pd.DataFrame:
        key = ", ".join(keys.q(name) for name in keys.RACE_KEY)
        sql = f"""
            WITH latest AS (
                SELECT {keys.rid_expr()} AS race_id, TRY_CAST(馬番 AS INTEGER) AS horse_no, TRY_CAST(確定着順 AS INTEGER) AS finish
                FROM se
                WHERE 開催年 || 開催月日 BETWEEN ? AND ?
                QUALIFY row_number() OVER (PARTITION BY {key}, 馬番 ORDER BY データ区分 DESC, データ作成年月日 DESC) = 1
            )
            SELECT race_id, horse_no, finish FROM latest WHERE horse_no > 0 AND finish > 0 ORDER BY race_id, horse_no
        """
        return self.con.execute(sql, [day_from, day_to]).df()
