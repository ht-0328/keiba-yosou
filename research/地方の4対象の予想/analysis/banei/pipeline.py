"""1段目の予想（種ごと）ができたあとの、2段目 → 組の表 → 混ぜた表 を、どの期間でも同じように作る部品。"""

from __future__ import annotations

import pandas as pd

import ability
import n06_stage2
import n07_candidates
import n12_blend
import stage2


def tables(period: str, minutes: int, seeds: list[int], first: str = "2024-01") -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """使う形・使わない形・混ぜた形の（馬の表, 組の表）。混ぜた形の馬の表は、使う形のもの（印に使う）。"""
    deck = n06_stage2.deck(minutes, seeds, period)
    seen, blind = n06_stage2.walk(deck, first=first), n06_stage2.walk(deck, blind=True, first=first)
    blind["m"] = ability.softmax(blind["crowd"].to_numpy(), ability.starts_of(blind["race_id"].to_numpy()))
    with_odds, without = (n07_candidates.build(table[n06_stage2.KEEP], minutes, period) for table in (seen, blind))
    return {"使う": (seen, with_odds), "使わない": (blind, without), "混ぜる": (seen, n12_blend.blend(with_odds, without))}


def blind_backup(period: str, seeds: list[int], first: str = "2024-01") -> tuple[pd.DataFrame, pd.DataFrame]:
    """オッズが古いか無いレースのための、オッズを使わない形（出走の表の馬だけで作る）。"""
    import n04_ability

    table = n06_stage2.scores(seeds, period)
    features, _ = n04_ability.load(period)
    facts = features[["race_id", "horse_no", "date", "place", "abnormal", "win", "log_share", "waku", "heads", "water"]].rename(columns={"win": "won"})
    table = table.merge(facts, on=["race_id", "horse_no"]).assign(win=1.0, place_low=1.0, place_high=1.0, win_before=1.0)
    table = stage2.prepare(table)
    table["final_share"] = stage2.centred(table.assign(final=table["log_share"].fillna(table.groupby("race_id")["log_share"].transform("min"))), "final")
    out = n06_stage2.walk(table, blind=True, first=first)
    out["m"] = ability.softmax(out["crowd"].to_numpy(), ability.starts_of(out["race_id"].to_numpy()))
    out[["win", "place_low", "place_high"]] = float("nan")
    return out, n07_candidates.build(out[n06_stage2.KEEP], 14, period)
