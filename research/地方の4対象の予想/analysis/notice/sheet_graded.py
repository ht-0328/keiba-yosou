"""交流重賞の判断と材料（graded/g_card.Card）を、通知の Material にする。

確率は strategy.py が馬を選ぶのに使ったもの（オッズがあれば市場の勝つ確率、無ければ専用の予想）から、同じ着順の部品で作る。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

for folder in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[1] / "graded"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import base  # noqa: E402
import decision  # noqa: E402
import tickets  # noqa: E402
from g_card import Card, runners  # noqa: E402
from material import Material  # noqa: E402


def horses_of(card: Card) -> pd.DataFrame:
    table, usable = runners(card)
    order = tickets.order_table(table["m"].to_numpy(float), *card.params["powers"])
    first, second, third = order.sum(axis=(1, 2)), order.sum(axis=(0, 2)), order.sum(axis=(0, 1))
    return pd.DataFrame({"horse_no": table["horse_no"].astype(int), "rank": table["pop"].astype(float) if usable else float("nan"), "odds": table["win"].astype(float) if usable else float("nan"),
                         "p_win": first, "p_top2": first + second, "p_top3": first + second + third})


def material(card: Card, made: decision.Decision) -> Material:
    return Material(made, horses_of(card), card.sold)


def collect(period: str, no_odds: bool = False) -> list[Material]:
    """保存済みの予想から、期間の全レースの判断。有効な買い目を作れないレース（中止など）は入らない。``no_odds`` は、どのレースもオッズが届かなかったものとして、代替の買い目で作る。"""
    from dataclasses import replace

    import g_cards
    import strategy

    out = []
    for seen in g_cards.cards(str(base.MAIN_MINUTES), (period,))[0].values():
        card = replace(seen, has_odds=False) if no_odds else seen
        try:
            out.append(material(card, strategy.decide(card)))
        except strategy.NoTicket as reason:
            print(reason, flush=True)
    return out
