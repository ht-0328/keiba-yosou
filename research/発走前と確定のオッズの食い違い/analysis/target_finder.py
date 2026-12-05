"""通知が予想したレースから、比べる対象のレースを決める。"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import duckdb

from 共通 import keys

from .notified_race import NotifiedRace
from .notified_races import NotifiedRaces
from .odds_state_editor import FINAL_STAGES, ODDS_PARENTS

#: 単勝オッズの親の表と子の表。
_WIN_PARENT, _WIN_ODDS = "o1", "o1__単勝オッズ"
#: 通知のときに見える断面のデータ区分（1 中間・2 前日売最終）。
_BEFORE_DEADLINE: tuple[str, ...] = ("1", "2")
#: 記録の単勝オッズ（倍）を、元DB の形（10倍の整数）にする倍率。
_ODDS_SCALE = 10


class TargetFinder:
    """``find`` は、通知のレースのうち確定のオッズが全部の券種にあるものを残し、通知が見た単勝オッズの断面（``seen``）を付けて返す。

    確定のオッズが届いていないレース（開催の当日・中止）は、確定の状態を作れないので対象にしない。
    通知が見た断面は、記録の単勝オッズ（全頭）と同じ値の断面のうち、予想を作った時刻までのいちばん新しいもの。
    通知は予想を作り終える 1〜3分前にオッズを取り込むので、作った時刻だけで区切ると、通知が見ていない断面が残る。
    DB は手を入れる前の写し（か元DB）を渡す。読むだけ。
    """

    def __init__(self, con: duckdb.DuckDBPyConnection, notified: NotifiedRaces) -> None:
        self._con = con
        self._notified = notified

    def find(self) -> list[NotifiedRace]:
        """rid の順。"""
        return [replace(race, seen=self._seen(race)) for race in self._notified.read() if self._has_final(race.rid)]

    def _has_final(self, rid: str) -> bool:
        is_final = f"{keys.q('データ区分')} IN {keys.sql_list(FINAL_STAGES)}"
        counts = (self._con.execute(f"SELECT count(*) FROM {parent} WHERE {keys.rid_expr()} = ? AND {is_final}", [rid]).fetchone()[0]
                  for parent in ODDS_PARENTS)
        return all(counts)

    def _seen(self, race: NotifiedRace) -> str | None:
        recorded = _tenths(self._notified.forecast(race))
        if not recorded:
            return None
        matched = [at for at, odds in self._snapshots(race).items() if all(odds.get(no) == value for no, value in recorded.items())]
        return max(matched, default=None)

    def _snapshots(self, race: NotifiedRace) -> dict[str, dict[int, int]]:
        """発表月日時分 → 馬番 → 単勝オッズ（10倍の整数）。予想を作った時刻までの、締め切り前の断面。"""
        at = keys.q("発表月日時分")
        sql = f"""
        SELECT h.{at}, TRY_CAST(o.{keys.q('馬番')} AS INTEGER), TRY_CAST(NULLIF(o.{keys.q('オッズ')}, '{keys.NO_ODDS}') AS INTEGER)
        FROM {_WIN_PARENT} AS h JOIN {keys.q(_WIN_ODDS)} AS o ON {keys.rid_expr('o')} = {keys.rid_expr('h')} AND o.{at} = h.{at}
        WHERE {keys.rid_expr('h')} = ? AND h.{keys.q('データ区分')} IN {keys.sql_list(_BEFORE_DEADLINE)} AND h.{at} <= ?
        """
        snapshots: dict[str, dict[int, int]] = {}
        for announced, horse_no, odds in self._con.execute(sql, [race.rid, race.cutoff]).fetchall():
            snapshots.setdefault(announced, {})[horse_no] = odds
        return snapshots


def _tenths(forecast: dict[str, Any]) -> dict[int, int]:
    """記録の単勝オッズ。馬番 → 10倍の整数（オッズの無い馬は入れない）。"""
    return {int(horse["horse_no"]): round(float(horse["win_odds"]) * _ODDS_SCALE)
            for horse in forecast.get("horses", []) if horse.get("win_odds") is not None and horse["win_odds"] == horse["win_odds"]}
