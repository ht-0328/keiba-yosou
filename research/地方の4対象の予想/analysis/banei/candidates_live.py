"""ばんえいの改善の案（1つ）: 並行記録が、決めた方式と同じ予想から、別の方式の名前で記録する（docs/改善研究の決まり.md・parallel/live_candidates.py）。

- 人気の無い馬の組の見込みを直す: 7番人気以下（買う時刻の単勝）の馬を含む組の期待値を FAR 倍、含まない組を NEAR 倍に直し、決めた方式の印と線をそのまま当てる。
  買わなかった組も入れた全部の組では、同じ期待値でも、7番人気以下の馬を含む組のほうが多く払い戻されていた（outsiders.py）。いまの期待値は2つの予想の積の平方根なので、
  2つの予想が食い違いやすい人気の無い馬の組で、控えめに出るため。回収率を保ったまま、買う組と利益を増やせるかを見る。
- 倍率は「作る」の期間・発走 14 分前の全部の組だけで測った値（n33_outsider_lines.py が、測り直した値と同じことを確かめる）。並行記録の中では測り直さない。
決めた方式（strategy.py）は変えない。中身を変えるときは、方式の名前も変える。
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

import runs  # noqa: F401
import backtest
import decision
import money
import outsiders
import strategy

FAR, NEAR = 1.13, 0.95
NAME = "人気の無い馬の組の見込みを直す"
Backup = tuple[pd.DataFrame, pd.DataFrame]
Made = tuple[list[decision.Decision], dict[str, str]]


def fixed(table: pd.DataFrame) -> pd.DataFrame:
    """期待値を直した組の表（outsiders.marked を付けた表を渡す）。"""
    times = np.where(table[outsiders.DEEPEST] >= outsiders.FROM, FAR, NEAR)
    return table.assign(ev=(table["ev"] * times).astype(table["ev"].dtype))


def corrected(minutes: int, horses: pd.DataFrame, table: pd.DataFrame, book: money.Book, backup: Backup) -> Made:
    """（判断, 作れなかったレース → 理由）。オッズが古いか無いレースは、決めた方式と同じく見送りになるので、``backup`` は直さずに渡す。"""
    return backtest.decisions("最後", horses, fixed(outsiders.marked(table, horses)), book, strategy.PLAN, backup=backup)


CANDIDATES: dict[str, Callable[[int, pd.DataFrame, pd.DataFrame, money.Book, Backup], Made]] = {NAME: corrected}
