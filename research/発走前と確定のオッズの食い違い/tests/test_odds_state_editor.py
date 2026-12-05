"""OddsStateEditor（写しの DB のオッズの断面を、通知のとき・確定の状態にそろえる）のテスト。合成DB だけを使う。"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import duckdb
import pytest

from 合成DB import synth

from 発走前と確定のオッズの食い違い.analysis.odds_state import OddsState
from 発走前と確定のオッズの食い違い.analysis.odds_state_editor import ODDS_PARENTS, OddsStateEditor

from .samples import notified

#: 断面（データ区分, 発表月日時分）。開催日は 0406、通知が予想を作ったのは 04060951。
EVE, BEFORE, AFTER, LAST, QUICK, FINAL = (("1", "04051900"), ("1", "04060945"), ("1", "04060955"), ("3", "04061001"),
                                          ("4", "04061010"), ("5", "00000000"))
STAGES = (EVE, BEFORE, AFTER, LAST, QUICK, FINAL)
#: 確定の状態にしたあとの、確定の断面（開催日の最後に発表された最終の断面に書き換わる）。
MOVED = ("3", "04062359")
#: 単勝オッズの子の表。
WIN_ODDS = "o1__単勝オッズ"


def _db(path: Path) -> tuple[Path, str, str]:
    """2レース（どちらも6つの断面が全部の券種にあり、単勝オッズの子が断面ごとに1行ある）の合成DB と、その rid。"""
    sample = synth.simple_race("20240406", "01").extend(synth.simple_race("20240406", "02"))
    for race_row in sample.ra:
        sample.odds += [(parent, synth.odds_header(race_row, parent, stage=stage, announced=announced))
                        for parent in ODDS_PARENTS for stage, announced in STAGES]
        sample.odds += [(WIN_ODDS, synth.odds_row(race_row, WIN_ODDS, "01", 20 + number, announced=announced))
                        for number, (_, announced) in enumerate(STAGES)]
    rids = ["".join(race_row[name] for name in synth.KEY_COLUMNS) for race_row in sample.ra]
    return synth.build_db(path, sample), rids[0], rids[1]


def _rows(con: duckdb.DuckDBPyConnection, table: str, rid: str, columns: str) -> list[tuple[str, ...]]:
    key = " || ".join(f'"{name}"' for name in synth.KEY_COLUMNS)
    return con.execute(f'SELECT {columns} FROM "{table}" WHERE {key} = ? ORDER BY "発表月日時分"', [rid]).fetchall()


def _stages(con: duckdb.DuckDBPyConnection, parent: str, rid: str) -> list[tuple[str, ...]]:
    return _rows(con, parent, rid, '"データ区分", "発表月日時分"')


def test_通知のときの状態は_作った時刻より後と締め切りのあとの断面を消す(tmp_path: Path) -> None:
    path, first, second = _db(tmp_path / "copy.duckdb")
    with duckdb.connect(str(path)) as con:
        changed = OddsStateEditor(con).as_notified([notified(first)])
        assert changed == 4 * len(ODDS_PARENTS)
        for parent in ODDS_PARENTS:
            assert _stages(con, parent, first) == [EVE, BEFORE]
            assert len(_stages(con, parent, second)) == len(STAGES), "対象でないレースは変えない"


def test_通知が見た単勝オッズの断面が分かっていれば_単複枠の表はそれより後を消す(tmp_path: Path) -> None:
    path, first, _ = _db(tmp_path / "copy.duckdb")
    with duckdb.connect(str(path)) as con:
        OddsStateEditor(con).as_notified([replace(notified(first), seen=EVE[1])])
        assert _stages(con, "o1", first) == [EVE]
        assert _stages(con, "o2", first) == [EVE, BEFORE], "ほかの表は作った時刻で区切る"


def test_確定の状態は_開催日の断面を消して_確定を最後の最終の断面に書き換える(tmp_path: Path) -> None:
    path, first, second = _db(tmp_path / "copy.duckdb")
    with duckdb.connect(str(path)) as con:
        changed = OddsStateEditor(con).as_final([notified(first)])
        assert changed == 5 * len(ODDS_PARENTS)                       # 開催日の4つを消し、確定の1つを書き換える
        for parent in ODDS_PARENTS:
            assert _stages(con, parent, first) == [EVE, MOVED], "前日の断面は残す"
            assert len(_stages(con, parent, second)) == len(STAGES)
        children = dict(_rows(con, WIN_ODDS, first, '"発表月日時分", "オッズ"'))
        assert children[MOVED[1]] == "0025" and FINAL[1] not in children, "確定の子の行は、親と同じ発表月日時分に付け直す"
        assert len(_rows(con, WIN_ODDS, second, '"発表月日時分"')) == len(STAGES)


def test_確定の断面が無いレースは_確定の状態にしても変えない(tmp_path: Path) -> None:
    path, first, _ = _db(tmp_path / "copy.duckdb")
    with duckdb.connect(str(path)) as con:
        con.execute("DELETE FROM o1 WHERE \"データ区分\" IN ('4', '5')")
        OddsStateEditor(con).as_final([notified(first)])
        assert _stages(con, "o1", first) == [EVE, BEFORE, AFTER, LAST]
        assert _stages(con, "o2", first) == [EVE, MOVED]


def test_オッズの状態は名前で選ぶ() -> None:
    assert OddsState.parse("確定") is OddsState.FINAL and OddsState.FINAL.uses_final_odds
    assert OddsState.parse("通知のとき・券種なし").pool_free and not OddsState.NOTIFIED.pool_free
    with pytest.raises(ValueError, match="オッズの状態"):
        OddsState.parse("前日")
