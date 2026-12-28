"""高知ファイナルの買い目を、こわした表から作り直して、保存された買い目と比べる部品（k01・k02 が使う）。

- こわし方: 区切り以後のレースの、着順・時計・通過順・人気・確定オッズを、同じレースの馬どうしででたらめに入れ替える。
- 買う時刻のオッズ（断面）と出馬表の列はこわさない。買い目が変われば、区切り以後の結果か確定オッズを使っていることになる。
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "kochi")]

import here  # noqa: E402
import backtest  # noqa: E402
import base  # noqa: E402
from broken import BET, different, shuffled  # noqa: E402,F401
import evaluate_final  # noqa: E402
import final_fit  # noqa: E402
import market  # noqa: E402
import odds  # noqa: E402

MINUTES = 14


def broken_reader(read: Callable, columns: list[str], first: str) -> Callable:
    """確定の表を読む関数を、``first``（日付8けた）以後のレースの値だけ入れ替えて返すものにする。"""
    def reader(*args) -> pd.DataFrame:
        table = read(*args)
        return shuffled(table, columns, (table["race_id"].str[:8] >= first).to_numpy())
    return reader


@contextmanager
def replaced(table_path: Path, first: str) -> Iterator[None]:
    """材料の表と確定オッズを、こわしたものに差し替える。"""
    kept = here.table_file, odds.entries, odds.final
    here.table_file = lambda *_: table_path
    odds.entries = broken_reader(odds.entries, ["final_win", "final_rank", "finish"], first)
    odds.final = broken_reader(odds.final, ["odds"], first)
    try:
        yield
    finally:
        here.table_file, odds.entries, odds.final = kept


def bets_of(table_path: Path, year: str, first: str) -> pd.DataFrame:
    """``year`` の全ファイナルの買い目（学ぶのは、その年より前だけのはず）。確定の値は ``first`` 以後をこわしてある。"""
    with replaced(table_path, first):
        start = f"{year}-01-01"
        data = final_fit.Data((MINUTES,))
        data.applied[MINUTES] = data.applied[MINUTES][data.applied[MINUTES]["race_date"] < f"{int(year) + 1}-01-01"]
        scores, _ = final_fit.walk(data, evaluate_final.NAMES, starts=[start])
        rows = market.finals(pd.read_parquet(table_path), MINUTES)
        rows = rows[rows["race_id"].str[:4] == year]
        board = backtest.board(MINUTES, "作る＋選ぶ", rows, scores[MINUTES], evaluate_final.spare_scores(data, rows, [start]), evaluate_final.powers_of(MINUTES))
        return backtest.bet_table(board, backtest.decided(board))


def saved() -> pd.DataFrame:
    parts = [pd.read_parquet(base.DATA / f"bets-{here.TARGET}-{period}-K{MINUTES}.parquet") for period in ("作る", "選ぶ")]
    return pd.concat(parts, ignore_index=True)
