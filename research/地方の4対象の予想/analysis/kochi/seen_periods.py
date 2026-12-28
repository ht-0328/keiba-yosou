"""改善研究の土台: もう見た3つの期間（作る・選ぶ・最後）を、同じ道すじで並べて読む部品。

- 「最後」は親が門を開け終えた期間。ここでは門を呼ばず（記録も増やさず）、記録に残る指紋と今の方式の文書が同じことだけを確かめてから読む。
- 決めた方式の点数は、作る・選ぶは年ごとに学んだもの（data/scores-本命-K<K>.parquet）、最後は 2026-03-31 までで1回学んだもの（k23_periods.py が作る）。
- ここで数えた成績は、どれも「使っていないデータでの結果」ではない。
"""

from __future__ import annotations

import hashlib
import json

import here
import base
import final_gate
import numpy as np
import odds
import pandas as pd
import race_view

PERIODS = ("作る", "選ぶ", "最後")
END = base.PERIODS[here.TARGET]["最後"][1]
#: 改善研究の表の置き場（決めた方式の表とは分ける）。
WORK = here.DATA / "改善"
WORK.mkdir(parents=True, exist_ok=True)


def read_opened() -> None:
    """もう開けてある「最後」の期間を、この処理の中で読めるようにする。"""
    mark = hashlib.sha256(final_gate.plan_file(here.TARGET).read_bytes()).hexdigest()[:16]
    log = (final_gate.FOLDER / "開けた記録.csv").read_text(encoding="utf-8").splitlines()
    if {row[2] for row in (line.split(",") for line in log) if row[1] == here.TARGET} != {mark}:
        raise PermissionError("高知ファイナルの最後の評価がまだか、開けたあとに方式の文書が変わっています")
    final_gate._opened.add(here.TARGET)


def period_of(race_id: pd.Series) -> np.ndarray:
    """race_id の日付から、期間の名前。"""
    day = race_id.str[:8]
    return np.select([day < here.CHOOSE_FROM.replace("-", ""), day < here.FINAL_FROM.replace("-", "")], PERIODS[:2], PERIODS[2])


def races() -> pd.DataFrame:
    """3期間の全ファイナル（中止も入る）。"""
    read_opened()
    parts = [odds.races(here.TARGET, period).assign(period=period) for period in PERIODS]
    return pd.concat(parts, ignore_index=True)


def horses(minutes: int) -> pd.DataFrame:
    """買う時刻に見えていた馬の表と、決めた方式の点数（k23_periods.py の出力）。オッズの無いレースも入る（odds は空、source=オッズなし）。"""
    return pd.read_parquet(WORK / f"horses-K{minutes}.parquet")


def powers(minutes: int) -> dict[int, dict[str, np.ndarray]]:
    """売れ方の指数（年 → 券種 → 指数）。決めた方式と同じ値。"""
    found = json.loads((here.DATA / f"price-K{minutes}.json").read_text(encoding="utf-8"))
    return {int(year): {ticket: np.array(value) for ticket, value in part.items()} for year, part in found.items()}


def sold(ids: set[str]) -> dict[str, set[str]]:
    table = pd.read_parquet(base.DATA / "sold.parquet")
    table = table[(table["sold"] == 1) & table["race_id"].isin(ids)]
    return table.groupby("race_id")["ticket"].agg(set).to_dict()


def views(minutes: int, scores: pd.DataFrame | None = None, table: pd.DataFrame | None = None) -> list[race_view.RaceView]:
    """買う時刻のオッズのあるレースの RaceView（日付の順）。``scores`` を渡すと、決めた方式の点数の代わりに使う。"""
    table = horses(minutes) if table is None else table
    table = table[table["odds"].notna()]
    own = scores if scores is not None else table[["race_id", "horse_no", "s1", "s2", "s3"]]
    rows = table.drop(columns=["s1", "s2", "s3"], errors="ignore")
    on_sale = sold(set(rows["race_id"]))
    rows = rows[rows["race_id"].isin(set(on_sale))]
    return race_view.views(rows, own, powers(minutes), on_sale)
