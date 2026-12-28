"""もう見た3期間の Board（backtest.Board）を、古いオッズに当てて作る部品。

断面の作り方（発走 K 分前までに届いた発表・5分おきにだけ届く発表）と、学んだ予想を当てる道すじは、監査の部品（audit/old_odds.py・a13_old_kochi.py）をそのまま使う。
学んだ中身（予想・売れ方の指数）は 14 分前のまま、当てる断面だけを替える。並行記録の「届いた分の版」と同じ考え方。
"""

from __future__ import annotations

import dataclasses
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path

import here
import backtest
import final_fit
import odds
import pandas as pd
import seen_periods

sys.path.append(str(Path(__file__).resolve().parents[1] / "audit"))

import a13_old_kochi as audited  # noqa: E402
import old_odds  # noqa: E402

Boards = dict[str, backtest.Board]


def sources() -> list[audited.Source]:
    """作る・選ぶ（年ごとに、それより前だけで学ぶ）と、最後（2026-03-31 までで1回学ぶ）。"""
    return [audited.Source("作る＋選ぶ", ("作る", "選ぶ"), here.FINAL_FROM, final_fit.STARTS[:-1]), audited.Source("最後", ("最後",), seen_periods.END, [here.FINAL_FROM])]


def part(board: backtest.Board, period: str) -> backtest.Board:
    """1つの期間だけの Board。"""
    races = board.races[seen_periods.period_of(board.races["race_id"]) == period].reset_index(drop=True)
    ids = set(races["race_id"])
    return dataclasses.replace(board, races=races, normal=[view for view in board.normal if view.race_id in ids], fallback=[view for view in board.fallback if view.race_id in ids])


def each(versions: Iterable[old_odds.Version]) -> Iterator[tuple[old_odds.Version, Boards]]:
    """版ごとの（版, 期間 → Board）。案の関数は断面を自分でも読むので、次の版を取り出すまでは、読む断面を差し替えたままにしておく。"""
    seen_periods.read_opened()
    powers = seen_periods.powers(old_odds.LEARNED)
    ready = [(source, *audited.learned(source, old_odds.LEARNED)) for source in sources()]
    for version in versions:
        odds._raw = old_odds.OldOdds(version.series)
        found: Boards = {}
        for source, data, models in ready:
            whole = audited.board_of(source, version.minutes, data, models, powers)
            found |= {period: part(whole, period) for period in source.parts}
        yield version, found
    odds._raw = audited.ORIGINAL


def ages(version: old_odds.Version) -> pd.Series:
    """race_id → 使った断面が、発走の何分前に発表されたものか。"""
    rows = pd.read_parquet(old_odds.SECTIONS, columns=["race_id", "minutes_before"], filters=[("series", "==", version.series), ("minutes", "==", version.minutes)])
    return rows.set_index("race_id")["minutes_before"]
