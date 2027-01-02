"""発走前の板の組に点数を付け、高い順に1レースの上限まで買って、見込みと実際の払戻を数える。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..analysis.combo_year import ComboYear
from ..analysis.obi_rules import OBI_YEN, RACE_BUDGET_YEN, UNIT_YEN

_FLOOR = 1e-12


def normalized(values: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """レースごとに合計 1 にそろえる。``starts`` は最後に行の総数を付けた、レースごとの最初の行。"""
    total = np.add.reduceat(values, starts[:-1])
    return values / np.repeat(np.maximum(total, _FLOOR), np.diff(starts))


def fill_budget(order: np.ndarray, stake: np.ndarray, budget: float = RACE_BUDGET_YEN) -> np.ndarray:
    """並びの順に、予算に入る組だけを積む（入らない組は飛ばして次を見る）。買った行の番号。"""
    rows, remaining = [], float(budget)
    for row in order:
        if remaining < UNIT_YEN:
            break
        if stake[row] <= remaining:
            rows.append(row)
            remaining -= stake[row]
    return np.array(rows, dtype=np.int64)


def settle_races(combos: ComboYear, final: np.ndarray, score: np.ndarray, stake: np.ndarray, allowed: np.ndarray, measures: dict[str, np.ndarray]) -> pd.DataFrame:
    """レースごとに、``allowed`` の組を ``score`` の高い順に 1万円まで積んで、投資・見込み・実際の払戻を数える。

    ``combos.odds`` は発走前のオッズ、``final`` は確定オッズ、``measures`` は見込みを数える確率（名前 → 組ごとの確率）。
    列: picked（買った行の番号）・投資・組・払戻・帯・的中と、確率ごとの「帯の見込み」「当たる見込み」「見込みの払戻」。
    """
    rows = []
    for at in range(combos.race_count):
        part = np.arange(combos.starts[at], combos.starts[at + 1])
        candidates = part[allowed[part] & (stake[part] <= RACE_BUDGET_YEN)]
        picked = fill_budget(candidates[np.argsort(-score[candidates], kind="stable")], stake)
        paid = stake[picked]
        reaches = paid * final[picked] >= OBI_YEN
        back = paid * combos.payout[picked].astype(np.float64) / UNIT_YEN
        row = {"picked": picked, "投資": paid.sum(), "組": len(picked), "払戻": float(back.sum()), "帯": bool(back.sum() >= OBI_YEN), "的中": bool(back.sum() > 0)}
        for name, chance in measures.items():
            row[f"帯の見込み（{name}）"] = float(chance[picked][reaches].sum())
            row[f"当たる見込み（{name}）"] = float(chance[picked].sum())
            row[f"見込みの払戻（{name}）"] = float((chance[picked] * final[picked] * paid).sum())
        rows.append(row)
    return pd.DataFrame(rows)
