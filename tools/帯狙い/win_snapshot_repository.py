"""発走の N 分前の単勝オッズ（時系列オッズの断面）を、開催日の範囲でまとめて読む（1 SQL）。"""

from __future__ import annotations

import duckdb
import pandas as pd

from 共通 import facts, keys

#: レースの表、オッズ1（単複枠）の親、馬番ごとの単勝オッズの子。
_RACE_TABLE, _HEADER_TABLE, _ODDS_TABLE = "ra", "o1", "o1__単勝オッズ"
_ANNOUNCED, _POST = "発表月日時分", "発走時刻"
_HEADER_COLUMNS = (*keys.RACE_KEY, "データ区分", _ANNOUNCED)
_ODDS_COLUMNS = (*keys.RACE_KEY, _ANNOUNCED, "馬番", "オッズ")
#: 中間の断面のデータ区分（発表月日時分が入るのは中間だけ）と、単勝オッズの「無投票」、オッズの桁（10倍の文字列）。
_INTERIM_STAGE, _NO_ODDS, _ODDS_SCALE = "1", "0000", 10.0
#: 断面として認める幅（分）。発走の N 分前から N＋この値 分前までの、いちばん新しい断面を使う。
WINDOW_MINUTES = 15


def picked_clause(header: str) -> str:
    """``WITH`` の中身。``picked``（race_id・announced）に、レースごとの、発走の N 分前に使う断面の発表月日時分を作る。

    ``header`` はオッズの親の表（``o1``〜``o6``。データ区分と発表月日時分のある関係）。引数は ``picked_params``。
    """
    announced, post, day = keys.q(_ANNOUNCED), keys.q(_POST), keys.race_date_expr()
    return f"""races AS (
            SELECT {keys.rid_expr()} AS race_id, {keys.q('開催月日')} AS race_mmdd,
                   CAST(substr({post}, 1, 2) AS INTEGER) * 60 + CAST(substr({post}, 3, 2) AS INTEGER) AS post_minute
            FROM {_RACE_TABLE}
            WHERE {keys.jra_only()} AND {day} >= ? AND {day} <= ? AND length(trim({post})) = 4 AND trim({post}) <> '0000'
            {keys.latest_qualify(keys.RACE_KEY)}
        ), snapshots AS (
            SELECT {keys.rid_expr('h')} AS race_id, h.{announced} AS announced,
                   CAST(substr(h.{announced}, 5, 2) AS INTEGER) * 60 + CAST(substr(h.{announced}, 7, 2) AS INTEGER) AS announced_minute
            FROM {header} AS h
            WHERE h.{keys.q('データ区分')} = '{_INTERIM_STAGE}' AND length(h.{announced}) = 8
        ), picked AS (
            SELECT r.race_id, max(s.announced) AS announced
            FROM races AS r JOIN snapshots AS s ON s.race_id = r.race_id AND substr(s.announced, 1, 4) = r.race_mmdd
            WHERE r.post_minute - s.announced_minute >= ? AND r.post_minute - s.announced_minute < ?
            GROUP BY r.race_id
        )"""


def picked_params(first: str, last: str, minutes: int) -> list[object]:
    """``picked_clause`` の引数（開催日の範囲 ``YYYY-MM-DD`` と、発走の何分前か）。"""
    return [first, last, minutes, minutes + WINDOW_MINUTES]


class WinSnapshotRepository:
    """``read`` は、開催日が ``first``〜``last``（``YYYY-MM-DD``）の中央のレースについて、発走の ``minutes`` 分前の単勝オッズを馬ごとに返す。

    断面は時系列オッズ（``o1`` のデータ区分 1）の ``発表月日時分``（MMDDhhmm）で見分ける。発走時刻（``ra``）の ``minutes`` 分前から
    ``minutes + WINDOW_MINUTES`` 分前までに発表された、いちばん新しい断面を使う（その幅に断面が無いレースは返さない）。
    列は race_id・announced（MMDDhhmm）・combo（馬番2桁）・odds（倍。無投票は欠損値）。
    例: 発走 15:40・``minutes`` 10 なら、15:15〜15:30 に発表された断面のうち、いちばん新しいもの。
    """

    def read(self, con: duckdb.DuckDBPyConnection, first: str, last: str, minutes: int) -> pd.DataFrame:
        header = facts.optional_relation(con, _HEADER_TABLE, _HEADER_COLUMNS)
        child = facts.optional_relation(con, _ODDS_TABLE, _ODDS_COLUMNS)
        sql = f"""
        WITH {picked_clause(header)}
        SELECT p.race_id, p.announced, o.{keys.q('馬番')} AS combo,
               TRY_CAST(NULLIF(o.{keys.q('オッズ')}, '{_NO_ODDS}') AS INTEGER) / {_ODDS_SCALE} AS odds
        FROM picked AS p JOIN {child} AS o ON {keys.rid_expr('o')} = p.race_id AND o.{keys.q(_ANNOUNCED)} = p.announced
        WHERE TRY_CAST(o.{keys.q('馬番')} AS INTEGER) IS NOT NULL
        ORDER BY p.race_id, combo
        """
        return con.execute(sql, picked_params(first, last, minutes)).df().astype({"race_id": str, "combo": str})
