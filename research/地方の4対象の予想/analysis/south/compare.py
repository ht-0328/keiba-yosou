"""値を付けた候補の表どうしを、同じ買い方（単勝・枠連・枠単の、期待値が線以上の組を全部・払戻均等）で比べる部品。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import setup

import bench
import common
import plans
import pricing

LINES = (1.0, 1.05, 1.10, 1.15)
KINDS = ("単勝", "枠連", "枠単")
HEAD = ["形", "時刻", *[f"対数尤度 {kind}（{name}）" for kind in KINDS for name in setup.PERIODS], *[f"{name} 期待値{line:.2f}〜" for line in LINES for name in setup.PERIODS]]


def likelihood(table: pd.DataFrame) -> dict[tuple[str, str], float]:
    """当たった組に付けた確率の対数の平均（券種・期間ごと）。"""
    won = table[table["paid"] > 0]
    return {(kind, name): float(np.log(won.loc[(won["ticket"] == kind) & (won["race_date"] >= first) & (won["race_date"] < end), "p"]).mean())
            for kind in KINDS for name, (first, end) in setup.PERIODS.items()}


def returns(table: pd.DataFrame, line: float, kinds: tuple[str, ...] = KINDS, title: str = "") -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    races = plans.by_race(plans.chosen(table, plans.Form(title, kinds, ev=line)))
    return races, bench.spans(races.rename(columns={"ret": "paid"}), setup.PERIODS)


def row(title: str, offset: int, table: pd.DataFrame, group: str, note: str = "") -> list[str]:
    """比べの表の1行。試した形の記録にも残す。"""
    fit, cells = likelihood(table), []
    for line in LINES:
        races, found = returns(table, line, title=title)
        bench.record(group, f"K{offset} {title} 期待値{line:.2f}以上", races.rename(columns={"ret": "paid"}), note)
        cells += [f"{found[name]['回収率'] * 100:.0f}（{found[name]['除5'] * 100:.0f}・{found[name]['購入率']:.0%}）" for name in setup.PERIODS]
    return [title, str(offset), *[f"{fit[(kind, name)]:.4f}" for kind in KINDS for name in setup.PERIODS], *cells]


def table_text(rows: list[list[str]]) -> str:
    return common.table(HEAD, rows)


def priced(table: pd.DataFrame, views: dict[str, list[str]]) -> pd.DataFrame:
    """確率の見方（列の名前）を差し替えて値を付け直す。"""
    old = dict(pricing.VIEWS)
    try:
        pricing.VIEWS.update(views)
        return pricing.walk(table)
    finally:
        pricing.VIEWS.update(old)
