"""1レースの各入力（オッズ・馬体重・馬場・取消）の、いま見えているいちばん新しい発表時刻を読む。"""

from __future__ import annotations

import duckdb

from 共通 import facts, keys

_ANNOUNCED = "発表月日時分"
#: 表 → 入力の名前。レースごとの表（鍵6列）。オッズは締め切り前の断面（データ区分 1〜3）だけを見る。
_ODDS: dict[str, str] = {"o1": "単勝・複勝・枠連のオッズ", "o2": "馬連のオッズ", "o3": "ワイドのオッズ", "o4": "馬単のオッズ",
                         "o5": "3連複のオッズ", "o6": "3連単のオッズ"}
_REPORTS: dict[str, str] = {"wh": "馬体重", "av": "出走取消・競走除外"}
#: 開催日・競馬場ごとの表（レース番号を持たない）と、その鍵。
_MEETING_TABLE, _MEETING_NAME = "we", "天候・馬場状態"
_MEETING_KEY: tuple[str, ...] = keys.RACE_KEY[:-1]


#: 行はあるが、発表時刻が入っていない入力の書き方（実DB の馬体重の速報がこの形）。
NO_TIME = "あり（発表時刻の記録なし）"


class InputTimesRepository:
    """``read`` は 入力の名前 → 発表時刻（``MM-DD hh:mm``。行はあるが発表時刻の入っていない入力は ``NO_TIME``、その入力がまだ無ければ None）。予想の結果に残して、
    どの時点の値で予想したかをあとで確かめられるようにする。基準時刻を入れた接続（``AsOfView``）では、その時刻に見えていた行だけを見る。
    表の無い DB では、その入力は None。

    例: ``{"単勝・複勝・枠連のオッズ": "12-19 15:28", "馬連のオッズ": "12-19 15:28", …, "馬体重": "12-19 14:31", "出走取消・競走除外": None}``。
    """

    def __init__(self, con: duckdb.DuckDBPyConnection) -> None:
        self._con = con

    def read(self, race_id: str) -> dict[str, str | None]:
        condition, values = keys.rid_condition(race_id)
        meeting = " AND ".join(f"{keys.q(name)} = ?" for name in _MEETING_KEY)
        open_stages = f"AND {keys.q('データ区分')} IN {keys.sql_list(keys.ODDS_BEFORE_FINAL_STAGES)}"
        parts = [self._part(table, name, f"{condition} {open_stages}", ("データ区分",)) for table, name in _ODDS.items()]
        parts += [self._part(table, name, condition) for table, name in _REPORTS.items()]
        parts.append(self._part(_MEETING_TABLE, _MEETING_NAME, meeting, key=_MEETING_KEY))
        counts = len(_ODDS) + len(_REPORTS)
        rows = self._con.execute(" UNION ALL ".join(parts), [*values * counts, *values[:len(_MEETING_KEY)]]).fetchall()
        return {name: _shown(announced, found) for name, announced, found in rows}

    def _part(self, table: str, name: str, condition: str, extra: tuple[str, ...] = (), key: tuple[str, ...] = keys.RACE_KEY) -> str:
        relation = facts.optional_relation(self._con, table, (*key, _ANNOUNCED, *extra))
        valid = f"length({keys.q(_ANNOUNCED)}) = 8 AND {keys.q(_ANNOUNCED)} <> '00000000'"
        return (f"SELECT '{name}' AS name, max({keys.q(_ANNOUNCED)}) FILTER (WHERE {valid}) AS announced, count(*) AS found "
                f"FROM {relation} WHERE {condition}")


def _shown(announced: str | None, found: int) -> str | None:
    """``MMDDhhmm`` を ``MM-DD hh:mm`` に。行はあるが時刻が無ければ ``NO_TIME``、行が無ければ None。"""
    if announced:
        return f"{announced[:2]}-{announced[2:4]} {announced[4:6]}:{announced[6:]}"
    return NO_TIME if found else None
