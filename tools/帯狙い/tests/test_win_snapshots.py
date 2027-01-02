"""発走前の単勝オッズの断面を取り出す道具のテスト。架空の値を入れた一時の DB だけを使う。"""

from __future__ import annotations

import duckdb
import pandas as pd

from 共通 import keys

from 帯狙い.win_snapshot_repository import WinSnapshotRepository
from 帯狙い.win_snapshots import merge

_RID = {"開催年": "2026", "開催月日": "1004", "競馬場コード": "05", "開催回[第N回]": "04", "開催日目[N日目]": "01", "レース番号": "11"}


def _con() -> duckdb.DuckDBPyConnection:
    """発走 15:40 のレースが1つ。断面は 15:10・15:20・15:28・15:35（と前日 15:20）。"""
    con = duckdb.connect()
    key_columns = ", ".join(f'"{name}" VARCHAR' for name in keys.RACE_KEY)
    key_values = ", ".join(f"'{_RID[name]}'" for name in keys.RACE_KEY)
    con.execute(f'CREATE TABLE ra ({key_columns}, "データ区分" VARCHAR, "データ作成年月日" VARCHAR, "発走時刻" VARCHAR)')
    con.execute(f"INSERT INTO ra VALUES ({key_values}, '7', '20261005', '1540')")
    con.execute(f'CREATE TABLE o1 ({key_columns}, "データ区分" VARCHAR, "発表月日時分" VARCHAR)')
    con.execute(f'CREATE TABLE "o1__単勝オッズ" ({key_columns}, "発表月日時分" VARCHAR, "馬番" VARCHAR, "オッズ" VARCHAR)')
    for announced, first, second in (("10031520", "0030", "0090"), ("10041510", "0031", "0080"), ("10041520", "0032", "0070"),
                                     ("10041528", "0033", "0000"), ("10041535", "0034", "0050")):
        con.execute(f"INSERT INTO o1 VALUES ({key_values}, '1', '{announced}')")
        con.execute(f"INSERT INTO \"o1__単勝オッズ\" VALUES ({key_values}, '{announced}', '01', '{first}'), ({key_values}, '{announced}', '02', '{second}')")
    return con


def test_発走の10分前は_幅の中のいちばん新しい断面を返す_無投票は欠損値() -> None:
    frame = WinSnapshotRepository().read(_con(), "2026-10-01", "2026-10-31", 10)
    assert frame["announced"].tolist() == ["10041528", "10041528"] and frame["combo"].tolist() == ["01", "02"]
    assert frame["odds"].iloc[0] == 3.3 and pd.isna(frame["odds"].iloc[1])
    assert frame["race_id"].iloc[0] == "".join(_RID[name] for name in keys.RACE_KEY)


def test_幅の中に断面が無いレースと_範囲の外の開催日は返さない() -> None:
    assert WinSnapshotRepository().read(_con(), "2026-10-01", "2026-10-31", 60).empty
    assert WinSnapshotRepository().read(_con(), "2026-11-01", "2026-11-30", 10).empty


def test_前の日の同じ時刻の断面は使わない() -> None:
    frame = WinSnapshotRepository().read(_con(), "2026-10-01", "2026-10-31", 20)
    assert frame["announced"].unique().tolist() == ["10041520"]


def test_とっておいた表は_取り出した範囲の行だけ入れ替わる(tmp_path) -> None:
    path = tmp_path / "pre10_win.parquet"
    old = pd.DataFrame({"race_id": ["2026093005010101", "2026100405040111"], "announced": ["09301200", "10041500"], "combo": ["01", "01"], "odds": [2.0, 9.9]})
    old.to_parquet(path, index=False)
    fresh = pd.DataFrame({"race_id": ["2026100405040111"], "announced": ["10041528"], "combo": ["01"], "odds": [3.3]})
    merged = merge(path, fresh, "2026-10-01", "2026-10-31")
    assert merged["odds"].tolist() == [2.0, 3.3] and pd.read_parquet(path)["announced"].tolist() == ["09301200", "10041528"]
