"""その日のレース・出走馬・発売の有無を、地方の元DB から読んで、本番の作業フォルダの表（races・entries・sold）に入れ直す。

並行記録は、開催のあとに元DB の写しから全部を取り出す（p03_extract.py）。本番は発走前なので、その日の行だけを、同じ部品（b01_extract.py の SQL）で読み直す。
- まだ走っていないレースは、出馬表の行（結果の列は空）がそのまま入る。終わったレースは、結果の速報が入っていれば、その行になる。
- 発売の有無（sold）は、通知が発走前に取ったオッズ（0B30）の見出しから読む。まだ取っていないレースは、行が無い。
- 前の日までの行は変えない（朝の準備が作ったもの）。
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import duckdb
import pandas as pd

import live_places  # noqa: F401
import b01_extract
import base

RACE_KEYS = ["race_id"]


def only_day(day: str) -> str:
    """b01_extract の読む範囲を、その日だけに絞る条件。"""
    return f"""{b01_extract.VENUES} AND "開催年" = '{day[:4]}' AND "開催月日" = '{day[5:7]}{day[8:10]}'"""


def read(con: duckdb.DuckDBPyConnection, day: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """その日の（レース, 4対象の出走馬, 4対象の発売の有無）。"""
    whole = b01_extract.WHERE
    b01_extract.WHERE = only_day(day)
    try:
        races = b01_extract.races(con)
        chosen = set(races.loc[races["target"] != base.OTHER, "race_id"])
        entries, sold = b01_extract.entries(con), b01_extract.sold(con)
    finally:
        b01_extract.WHERE = whole
    return races, entries[entries["race_id"].isin(chosen)].reset_index(drop=True), sold[sold["race_id"].isin(chosen)].reset_index(drop=True)


def merged(old: pd.DataFrame, new: pd.DataFrame, day: str) -> pd.DataFrame:
    """前の表の、その日のレースの行を、読み直した行に置き換える。列の並びは前の表のまま。"""
    stamp = day.replace("-", "")
    kept = old[old["race_id"].str[:8] != stamp]
    return pd.concat([kept, new[list(old.columns)]], ignore_index=True)


def swap(part: Path, path: Path, tries: int = 20) -> None:
    """書き終えた表に入れ替える。ほかのプロセスが読んでいる間は入れ替えられないので、少し待ってやり直す。"""
    for left in range(tries, 0, -1):
        try:
            return os.replace(part, path)
        except PermissionError:
            if left == 1:
                raise
            time.sleep(0.25)


def refresh(day: str) -> pd.DataFrame:
    """本番の作業フォルダの表を入れ直して、その日のレースの表（target の列つき）を返す。"""
    live_places.must_be_live()
    con = duckdb.connect(str(base.NV_COPY), read_only=True)
    try:
        con.execute("SET threads = 4")
        races, entries, sold = read(con, day)
    finally:
        con.close()
    for name, table in (("races", races), ("entries", entries), ("sold", sold)):
        path = base.DATA / f"{name}.parquet"
        part = path.with_name(f"{path.name}.{os.getpid()}.part")          # 書きかけの表を、ほかのプロセスに読ませない
        merged(pd.read_parquet(path), table, day).to_parquet(part, index=False)
        swap(part, path)
    return races
