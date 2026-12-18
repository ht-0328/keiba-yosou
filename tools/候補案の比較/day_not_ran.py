"""1開催日の各レースの、出走しなかった馬（出走取消・発走除外・競走除外）の馬番を元DB から読む。"""

from __future__ import annotations

from datetime import date

import duckdb

from 共通 import keys

#: 馬番ごとに新しい行の、出走しなかった異常区分の馬。
_SQL = f"""
SELECT race_id, horse_no FROM (
    SELECT {keys.rid_expr()} AS race_id, TRY_CAST(馬番 AS INTEGER) AS horse_no, {keys.q('異常区分コード')} AS abnormal
    FROM se
    WHERE 開催年 = ? AND 開催月日 = ? AND {keys.jra_only()}
    {keys.latest_qualify((*keys.RACE_KEY, '馬番'))}
) WHERE abnormal IN {keys.sql_list(keys.NOT_RAN_CODES)} AND horse_no IS NOT NULL ORDER BY race_id, horse_no
"""


class DayNotRan:
    def read(self, con: duckdb.DuckDBPyConnection, day: date) -> dict[str, frozenset[int]]:
        """レース ID → 出走しなかった馬の馬番。全頭が出走したレースは入らない。"""
        found: dict[str, set[int]] = {}
        for race_id, horse_no in con.execute(_SQL, [f"{day:%Y}", f"{day:%m%d}"]).fetchall():
            found.setdefault(str(race_id), set()).add(int(horse_no))
        return {race_id: frozenset(numbers) for race_id, numbers in found.items()}
