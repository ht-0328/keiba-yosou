"""元DB の写しの中で、レースのオッズの断面を「通知のとき」か「確定」の状態にそろえる。"""

from __future__ import annotations

from collections.abc import Sequence

import duckdb

from 共通 import keys

from .notified_race import NotifiedRace

#: オッズの親の表（単複枠・馬連・ワイド・馬単・3連複・3連単）。断面は親の行の ``データ区分`` と ``発表月日時分`` で見分ける。
ODDS_PARENTS: tuple[str, ...] = ("o1", "o2", "o3", "o4", "o5", "o6")
#: 確定の断面のデータ区分（4 確定・5 確定(月曜)）。
FINAL_STAGES: tuple[str, ...] = ("4", "5")
#: 通知が見た断面（``NotifiedRace.seen``）で区切る親の表。``seen`` は単勝オッズの断面なので、単複枠の表だけ。
_SEEN_PARENT = "o1"
#: 締め切りのあとに届く断面のデータ区分（3 最終・4 確定・5 確定(月曜)）。
_AFTER_DEADLINE: tuple[str, ...] = ("3", *FINAL_STAGES)
#: 開催日より前に発表された断面のデータ区分（1 中間・2 前日売最終）。前日のオッズとして残す。
_BEFORE_DEADLINE: tuple[str, ...] = ("1", "2")
#: 最終の断面のデータ区分（締め切り前の断面を読む部品が読む、いちばん遅い区分）。
_LAST_ANNOUNCED = "3"
#: 確定の断面に付け直す ``発表月日時分`` の時分。開催日のどの断面よりも後になる。
_END_OF_DAY = "2359"
#: 確定の断面を1レース1行にした一時の表。
_KEPT = "kept_final_rows"


class OddsStateEditor:
    """写しの DB の、オッズの親の行を消す・書き換える（元DB には使わない。写しにだけ使う）。

    予想の部品は、オッズを親の行から選ぶ（券種の支持と複勝は「確定があれば確定、無ければいちばん新しい断面」、単勝オッズと買い目の板は
    「締め切り前（中間・前日売最終・最終）のいちばん新しい断面」、オッズの動きの直しは「開催日より前の最後の中間の断面」）。
    子の行（馬番・組番ごとのオッズ）は、親の行と ``発表月日時分`` で結んで読む。

    - ``as_notified``: 通知が予想を作った時刻より後の断面と、締め切りのあとの断面（最終・確定）の親の行を消す。
      単複枠の表は、通知が見た単勝オッズの断面（``NotifiedRace.seen``）が分かっていれば、それより後を消す。
      残るのは、通知のときに元DB にあった断面だけ。予想し直すと、通知のときと同じ材料になる。
    - ``as_final``: 開催日に発表された締め切り前の断面と最終の断面の親の行を消し、確定の断面を「開催日の最後に発表された最終の断面」に
      書き換える（親のデータ区分と、親と子の ``発表月日時分``）。開催日より前の断面は残す。
      予想し直すと、単勝オッズも券種の支持も買い目の板も確定のオッズになり、前日のオッズは元のまま
      （学習と過去の確かめのときと同じ材料）。
    """

    def __init__(self, con: duckdb.DuckDBPyConnection) -> None:
        self._con = con

    def as_notified(self, races: Sequence[NotifiedRace]) -> int:
        """消した親の行の数。"""
        after = f"{keys.q('データ区分')} IN {keys.sql_list(_AFTER_DEADLINE)} OR {keys.q('発表月日時分')} > ?"
        return sum(self._count(f"DELETE FROM {parent} WHERE {keys.rid_expr()} = ? AND ({after})", [race.rid, _cutoff(race, parent)])
                   for race in races for parent in ODDS_PARENTS)

    def as_final(self, races: Sequence[NotifiedRace]) -> int:
        """消した親の行と、書き換えた親の行の数。確定の断面が無いレース（中止など）は変えない。"""
        rids = [race.rid for race in races]
        return sum(self._finalize(parent, rids) for parent in ODDS_PARENTS)

    def _finalize(self, parent: str, rids: list[str]) -> int:
        stage, at, day = keys.q("データ区分"), keys.q("発表月日時分"), keys.q("開催月日")
        self._con.execute(f"""
            CREATE OR REPLACE TEMP TABLE {_KEPT} AS
            SELECT {keys.rid_expr()} AS rid, arg_max({at}, {stage}) AS kept, any_value({day}) || '{_END_OF_DAY}' AS moved
            FROM {parent} WHERE {keys.rid_expr()} IN (SELECT unnest(?)) AND {stage} IN {keys.sql_list(FINAL_STAGES)} GROUP BY 1
        """, [rids])
        eve = f"p.{stage} IN {keys.sql_list(_BEFORE_DEADLINE)} AND substr(p.{at}, 1, 4) < p.{day}"
        deleted = self._count(f"DELETE FROM {parent} AS p USING {_KEPT} AS k WHERE {keys.rid_expr('p')} = k.rid AND p.{at} <> k.kept AND NOT ({eve})")
        for child in self._children(parent):
            self._con.execute(f"UPDATE {keys.q(child)} AS c SET {at} = k.moved FROM {_KEPT} AS k WHERE {keys.rid_expr('c')} = k.rid AND c.{at} = k.kept")
        updated = self._count(f"UPDATE {parent} AS p SET {stage} = '{_LAST_ANNOUNCED}', {at} = k.moved FROM {_KEPT} AS k "
                              f"WHERE {keys.rid_expr('p')} = k.rid AND p.{at} = k.kept")
        return deleted + updated

    def _children(self, parent: str) -> list[str]:
        """その親の子の表（``o1__単勝オッズ`` など）。"""
        rows = self._con.execute("SELECT table_name FROM information_schema.tables WHERE starts_with(table_name, ?) ORDER BY 1", [f"{parent}__"])
        return [row[0] for row in rows.fetchall()]

    def _count(self, sql: str, parameters: list[str] | None = None) -> int:
        """SQL を流して、変えた行の数を返す。"""
        return int(self._con.execute(sql, parameters or []).fetchone()[0])


def _cutoff(race: NotifiedRace, parent: str) -> str:
    """その親の表で、これより後に発表された断面を消す ``発表月日時分``。"""
    return race.seen if parent == _SEEN_PARENT and race.seen else race.cutoff
