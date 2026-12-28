"""過去のレース（または最後の評価の期間）の Card を、保存済みの表から作る。"""

from __future__ import annotations

import pandas as pd

from g_card import Card
from g_common import base

import odds
from c08_board import ability, params_for, sold_map


def cards(moment: str, periods: tuple[str, ...]) -> tuple[dict[str, Card], pd.DataFrame]:
    """``moment`` は「14」のような分か「確定」（参考）。返すのは race_id → Card と、断面の様子の表（race_id・state）。

    state: あり・古い（20 分を超える）・なし（手元に断面が無い）。古い・なし のレースも Card を作り、オッズは入れない。
    """
    tag = "-最後" if "最後" in periods else ""
    table, sold, found, states = ability(tag), sold_map(), {}, []
    for period in periods:
        races = odds.races(base.GRADED, period)
        if moment == "確定":
            win, low = [odds.final(ticket, base.GRADED, period).rename(columns={"a": "horse_no", "odds": name})[["race_id", "horse_no", name]] for ticket, name in (("単勝", "win"), ("複勝", "place_low"))]
            horses, state = win.merge(low, how="left", on=["race_id", "horse_no"]), {race: "あり" for race in win["race_id"].unique()}
        else:
            horses, _, heads = odds.live(base.GRADED, period, int(moment))
            state = {race: "古い" if stale else "あり" for race, stale in zip(heads["race_id"], heads["stale"])}
        entered = odds.entries(base.GRADED, period)
        entered = entered[~entered["abnormal"].isin(["1"])].assign(is_jra=lambda d: d["base_code"].isin(["1", "2"]))          # 1 = 出走取消（発売の前に抜けた馬）
        part = entered[entered["race_id"].isin(set(races["race_id"]))][["race_id", "horse_no", "frame", "is_jra"]].merge(table[["race_id", "horse_no", "p_own"]], on=["race_id", "horse_no"], how="left")
        part = part.merge(horses[["race_id", "horse_no", "win", "place_low"]], on=["race_id", "horse_no"], how="left")
        for race, rows in part.groupby("race_id"):
            found[race] = Card(race, rows.drop(columns="race_id"), sold.get(race, ()), params_for(int(race[:4])), state.get(race) == "あり")
            states.append((race, period, state.get(race, "なし")))
    return found, pd.DataFrame(states, columns=["race_id", "period", "state"])


def frames(card: Card) -> dict[int, int]:
    """発走時に走る馬の 馬番 → 枠番（オッズがあれば、単勝の付いている馬）。"""
    horses = card.horses[card.horses["win"] > 0] if card.has_odds and (card.horses["win"] > 0).sum() >= 3 else card.horses
    return dict(zip(horses["horse_no"].astype(int), horses["frame"].astype(int)))
