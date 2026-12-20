"""重賞の型の判定に使う材料を読む: 今回の出走馬と、同じ重賞のそれより前の開催の出走馬に、前走とそれまでの成績を付ける。"""

from __future__ import annotations

import duckdb
import pandas as pd

from 共通 import facts, keys, stakes

_ENTRY_TABLE = "stakes_sign_entry"
#: 出走の行からそのまま持っていく列（事実表と同じ名前）。結果の列（着順・単勝オッズ・人気）は、今回の出走馬では使わない。
_OWN = "race_id, CAST(race_date AS DATE) AS race_date, horse_id, horse_no, frame_no, body_weight, interval_days, style_before, runs_before"
_RESULT = "finish, win_odds, popularity"
#: 前走と、それまでの成績（そのレースの開催日より前の確定成績だけから作る）。
_HISTORY = """
    SELECT t.race_id, t.horse_id,
           arg_max(p.finish, p.race_date || p.race_id)      AS prev_finish,
           arg_max(p.popularity, p.race_date || p.race_id)  AS prev_popularity,
           arg_max(p.corner4, p.race_date || p.race_id)     AS prev_corner4,
           arg_max(p.last3f_rank, p.race_date || p.race_id) AS prev_last3f_rank,
           arg_max(p.distance_m, p.race_date || p.race_id)  AS prev_distance_m,
           count(*) FILTER (WHERE p.distance_m >= 1600)     AS long_runs_before
    FROM {target} t
    LEFT JOIN {facts} p ON p.horse_id = t.horse_id AND p.ran AND CAST(p.race_date AS DATE) < t.race_date
    GROUP BY ALL
"""


class StakesSignRepository:
    """``read`` は、今回のレース（確定前でもよい）の出走馬の行（``is_target`` が真）と、同じ重賞（特別競走番号）のそれより前の開催で
    出走した馬の行（偽）を、同じ列で返す。重賞でなければ空の表と None。

    列: race_id・race_date・horse_id・horse_no・frame_no・body_weight・interval_days・style_before・runs_before（出走の行の値）、
    prev_finish・prev_popularity・prev_corner4・prev_last3f_rank・prev_distance_m（前走）、long_runs_before（1600m 以上の出走数）、
    finish・win_odds・popularity（過去の開催だけ。今回の出走馬は欠け）。
    今回の出走馬は ``facts.build_entry_facts`` が事実表と同じ SQL で作るので、過去の開催と同じ式の値になる。

    例: 朝日杯FS の 2026年の出走馬 18頭と、2025年までの開催の全出走馬が返る。
    """

    def __init__(self, con: duckdb.DuckDBPyConnection) -> None:
        self._con = con

    def read(self, race_id: str) -> tuple[pd.DataFrame, str | None]:
        """返すのは（出走馬の表, 特別競走番号）。"""
        stakes.ensure_stakes_map(self._con)
        found = self._con.execute(f"SELECT stakes_no, CAST(race_date AS DATE) FROM {keys.q(stakes.STAKES_MAP_TABLE)} WHERE race_id = ?",
                                  [race_id]).fetchone()
        if found is None:
            return pd.DataFrame(), None
        stakes_no, day = found
        facts.ensure_facts(self._con)
        entry = keys.q(facts.build_entry_facts(self._con, facts.EntryScope(race_id), name=_ENTRY_TABLE))
        table = keys.q(facts.FACTS_TABLE)
        today = f"SELECT {_OWN}, NULL::INTEGER AS finish, NULL::DOUBLE AS win_odds, NULL::INTEGER AS popularity, true AS is_target FROM {entry}"
        past = (f"SELECT {_OWN}, {_RESULT}, false AS is_target FROM {table} "
                f"WHERE ran AND race_id IN (SELECT race_id FROM {keys.q(stakes.STAKES_MAP_TABLE)} WHERE stakes_no = ?) AND CAST(race_date AS DATE) < ?")
        wanted = f"({today} UNION ALL {past})"
        try:
            frame = self._con.execute(
                f"SELECT t.*, h.* EXCLUDE (race_id, horse_id) FROM {wanted} t JOIN ({_HISTORY.format(target=wanted, facts=table)}) h "
                f"USING (race_id, horse_id) ORDER BY t.race_date, t.race_id, t.horse_no", [stakes_no, day, stakes_no, day]).df()
        finally:
            self._con.execute(f"DROP TABLE IF EXISTS {entry}")
        return frame.assign(race_id=frame["race_id"].astype(str), horse_id=frame["horse_id"].astype(str)), str(stakes_no)
