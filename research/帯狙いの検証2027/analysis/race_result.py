"""1レースの買い目を確定の払戻で精算して、1行にする。"""

from __future__ import annotations

import numpy as np

from .combo_year import ComboYear
from .obi_rules import UNIT_YEN
from .race_bets import RaceBets


def settle(year: ComboYear, bets: RaceBets, blend: np.ndarray) -> dict[str, float]:
    """投資・払戻・点数と、当たった3連単の券の金額と払戻（いちばん大きいもの）、合わせた確率で見た当たる確率の合計を返す。"""
    payout = year.payout[bets.rows].astype(np.float64) * bets.stakes / UNIT_YEN
    best = int(np.argmax(payout)) if len(payout) else -1
    won = best >= 0 and payout[best] > 0
    return {
        "cost": bets.cost,
        "payout": float(payout.sum()) + bets.extra_payout,
        "points": float(len(bets.rows)),
        "hit_stake": float(bets.stakes[best]) if won else 0.0,
        "hit_payout": float(payout[best]) if won else 0.0,
        "hit_odds": float(year.odds[bets.rows[best]]) if won else 0.0,
        "chance": bets.chance,
        "chance_blend": float(blend[bets.rows].sum()),
        "extra_payout": bets.extra_payout,
    }
