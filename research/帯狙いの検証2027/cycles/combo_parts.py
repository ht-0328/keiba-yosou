"""組の表（``ComboYear``）から、レースの一部だけを取り出す・列を差し替える小さな関数。"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..analysis.combo_year import ComboYear

_FLOOR = 1e-12


def take_races(combos: ComboYear, races: np.ndarray) -> ComboYear:
    """``races``（レースの番号の並び。重複してよい）だけの組の表。"""
    sizes = np.diff(combos.starts)[races]
    rows = np.concatenate([np.arange(combos.starts[at], combos.starts[at + 1]) for at in races]) if len(races) else np.empty(0, dtype=np.int64)
    starts = np.append(0, np.cumsum(sizes)).astype(np.int64)
    return ComboYear(combos.year, combos.rids[races], starts, combos.dates[races], combos.odds[rows], combos.payout[rows], combos.q[rows],
                     combos.hv[rows], combos.lr[rows], combos.h[rows], combos.m[rows], combos.pop[rows])


def between(combos: ComboYear, first: str, last: str) -> np.ndarray:
    """開催日が ``first`` 以上 ``last`` 以下のレースの番号。"""
    return np.flatnonzero((combos.dates >= np.datetime64(first)) & (combos.dates <= np.datetime64(last)))


def without(combos: ComboYear, *names: str) -> ComboYear:
    """``names``（``hv``・``lr``）の材料を効かなくした組の表（対数が 0 になる値に差し替える）。"""
    neutral = {"hv": np.ones_like(combos.hv), "lr": np.zeros_like(combos.lr)}
    return replace(combos, **{name: neutral[name] for name in names})


def winner_log(combos: ComboYear, probability: np.ndarray) -> np.ndarray:
    """レースごとの、当たった組に付けていた確率の対数（同着で当たりが複数なら平均）。当たりの組が板に無いレースは NaN。"""
    hit = combos.payout > 0
    starts = combos.starts[:-1]
    total = np.add.reduceat(np.where(hit, np.log(np.maximum(probability, _FLOOR)), 0.0), starts)
    count = np.add.reduceat(hit.astype(np.float64), starts)
    return np.where(count > 0, total / np.maximum(count, 1.0), np.nan)
