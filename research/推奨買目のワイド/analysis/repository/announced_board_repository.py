"""1レース・1券種の、ある時刻までに発表された、いちばん新しい締め切り前の断面のオッズを読む。"""

from __future__ import annotations

import duckdb
import pandas as pd

from 共通 import facts, keys

from yosou.shared.betting import TicketType

#: 発表の時刻の列（月日時分の8桁）。
_ANNOUNCED = "発表月日時分"


class AnnouncedBoardRepository:
    """本番の ``AnnouncedTicketOddsRepository``（いちばん新しい断面）と同じ読み方で、発表が ``cutoff``（``MMDDhhmm``）以前の断面だけから選ぶ。
    保存済みの当日の予想を、その予想を作った時刻のオッズで作り直すのに使う。複勝・ワイドは最低オッズを ``odds``、最高オッズを ``odds_high`` に入れる。
    列は ``race_id``・``combo``（馬番か組番。2桁ずつ）・``odds``（倍）（・``odds_high``）。断面が無ければ空の表。"""

    def __init__(self, con: duckdb.DuckDBPyConnection, ticket_type: TicketType) -> None:
        self._con = con
        self._ticket_type = ticket_type

    def read(self, race_id: str, cutoff: str) -> pd.DataFrame:
        spec = self._ticket_type.spec
        low = "最低オッズ" if spec.has_odds_range else "オッズ"
        ranged = ("最高オッズ",) if spec.has_odds_range else ()
        parent = facts.optional_relation(self._con, spec.odds_parent, (*keys.RACE_KEY, "データ区分", _ANNOUNCED))
        child = facts.optional_relation(self._con, spec.odds_table, (*keys.RACE_KEY, _ANNOUNCED, spec.combo_column, low, *ranged))
        high = f', NULLIF(TRY_CAST(o.{keys.q("最高オッズ")} AS INTEGER), 0) / 10.0 AS odds_high' if ranged else ""
        sql = f"""
        WITH latest AS (
            SELECT h.{keys.q(_ANNOUNCED)} AS announced_at
            FROM {parent} AS h
            WHERE {keys.rid_expr('h')} = ? AND h.{keys.q('データ区分')} IN {keys.sql_list(keys.ODDS_BEFORE_FINAL_STAGES)}
              AND h.{keys.q(_ANNOUNCED)} <= ?
            ORDER BY announced_at DESC LIMIT 1
        )
        SELECT trim(o.{keys.q(spec.combo_column)}) AS combo, NULLIF(TRY_CAST(o.{keys.q(low)} AS INTEGER), 0) / 10.0 AS odds{high}
        FROM {child} AS o, latest
        WHERE {keys.rid_expr('o')} = ? AND o.{keys.q(_ANNOUNCED)} = latest.announced_at
          AND NULLIF(TRY_CAST(o.{keys.q(low)} AS INTEGER), 0) IS NOT NULL
        ORDER BY combo
        """
        return self._con.execute(sql, [race_id, cutoff, race_id]).df().assign(race_id=race_id)
