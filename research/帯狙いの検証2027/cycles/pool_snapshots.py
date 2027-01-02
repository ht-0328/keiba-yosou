"""発走の N 分前の馬連・複勝などの板から、馬ごとの「組に入る確率」を、開催日の範囲でまとめて読む。"""

from __future__ import annotations

import duckdb
import pandas as pd

from 共通 import facts, keys
from 帯狙い.win_snapshot_repository import picked_clause, picked_params
from yosou.shared.repository.pool_spec import PoolSpec

_ANNOUNCED = "発表月日時分"
_HEADER_COLUMNS = (*keys.RACE_KEY, "データ区分", _ANNOUNCED)


class PoolSnapshots:
    """``read`` は、券種 ``spec``（``POOLS`` の1つ。順不同の券種）の、発走の ``minutes`` 分前の板から見た馬ごとの確率を返す（列 race_id・no・share）。

    断面の選び方は単勝（``WinSnapshotRepository``）と同じ。オッズの逆数をレースで合計 1 にそろえ、組に入る馬ごとに足して ``spec.scale`` を掛ける
    （本番の材料「〜から見た…率」と同じ式。違うのは、確定や最新の断面ではなく、発走の N 分前の断面を使うところだけ）。
    例: 3頭のレースの馬連が 1-2 = 2倍・1-3 と 2-3 = 4倍なら、1番 0.75・2番 0.75・3番 0.5。
    """

    def __init__(self, con: duckdb.DuckDBPyConnection) -> None:
        self._con = con

    def read(self, spec: PoolSpec, first: str, last: str, minutes: int) -> pd.DataFrame:
        header = facts.optional_relation(self._con, spec.header, _HEADER_COLUMNS)
        child = facts.optional_relation(self._con, spec.table, (*keys.RACE_KEY, _ANNOUNCED, spec.combo, "オッズ", "最低オッズ", "最高オッズ"))
        day = f"({keys.col('開催年', 'o')} || {keys.col('開催月日', 'o')})"
        sql = f"""
        WITH {picked_clause(header)}, odds AS (
            SELECT p.race_id, trim({keys.col(spec.combo, 'o')}) AS combo, 1.0 / ({spec.price}) AS inverse
            FROM picked AS p JOIN {child} AS o ON {keys.rid_expr('o')} = p.race_id AND {keys.col(_ANNOUNCED, 'o')} = p.announced
            WHERE {day} BETWEEN ? AND ? AND ({spec.price}) > 0
        ), totals AS (
            SELECT race_id, sum(inverse) AS total FROM odds GROUP BY race_id
        ), split AS (
            SELECT odds.race_id, TRY_CAST(substr(odds.combo, (place.i - 1) * 2 + 1, 2) AS INTEGER) AS no, odds.inverse
            FROM odds CROSS JOIN (SELECT unnest(range(1, {spec.horses} + 1)) AS i) AS place
        )
        SELECT split.race_id, split.no, sum(split.inverse) / max(totals.total) * {spec.scale} AS share
        FROM split JOIN totals USING (race_id)
        GROUP BY split.race_id, split.no
        ORDER BY split.race_id, split.no
        """
        params = [*picked_params(first, last, minutes), first.replace("-", ""), last.replace("-", "")]
        return self._con.execute(sql, params).df().astype({"race_id": str})
