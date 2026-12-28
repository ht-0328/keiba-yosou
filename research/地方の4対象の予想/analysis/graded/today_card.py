"""写しにある出馬表から、1レースの印と買い目の形を出す（オッズは無いまま。買う時刻のオッズは本番で入る）。

    python today_card.py 2026122944140409

形の確かめ用なので、過去走は研究の期間（2026-04-01 より前）までしか読まない。だから専用の予想の順番は本番と違う（今年の走りが入っていない）。
本番で使うときは ``card_of(race_id, end=当日)`` に、買う時刻の単勝と複勝の下限（odds の表）を渡す。
"""

from __future__ import annotations

import sys

import pandas as pd

import c02_ratings
import c03_features
import c04_ability
import g_cards
import g_common as g
import strategy
from c08_board import params_for
from g_card import Card
from g_common import base, common

import decision
from 共通 import local_codes

GRADE_ORDER = {"A": 20, "B": 19, "C": 18}
UNGRADED_ORDER = local_codes.LOCAL_CLASS_ORDER["重賞"]          # 格の無い交流重賞（過去走の表と同じ並び順）
SIDE = {"1": "美浦", "2": "栗東"}
SEX = {"1": "牡", "2": "牝", "3": "セン"}
WEIGHT = {"1": "ハンデ", "2": "別定", "3": "馬齢", "4": "定量"}
PLANNED = ("単勝", "複勝")          # 発売の前の出馬表には発売の情報が無いので、必ず売る券種だけを見込む


def entry_rows(race_id: str) -> pd.DataFrame:
    """出馬表の行を、過去走の表と同じ列にする（結果の列は空）。"""
    race = pd.read_parquet(base.DATA / "races.parquet", filters=[("race_id", "==", race_id)]).iloc[0]
    entered = pd.read_parquet(base.DATA / "entries.parquet", filters=[("race_id", "==", race_id)], columns=["race_id", "frame", "horse_no", "horse_id", "base_code", "sex", "age", "jockey_code", "trainer_code", "weight_raw", "abnormal"])
    entered = entered[entered["abnormal"] != "1"]
    rows = pd.DataFrame({"race_id": race_id, "race_date": race["date"], "venue_code": race["venue"], "race_no": race["race_no"], "race_name": race["name"], "surface": "ダート", "distance_m": race["distance"], "condition_code": "0", "grade_code": race["grade"],
                         "class_order": GRADE_ORDER.get(race["grade"], UNGRADED_ORDER), "class_name": "", "frame_no": entered["frame"], "horse_no": entered["horse_no"], "horse_id": entered["horse_id"], "sex": entered["sex"].map(SEX), "age": entered["age"],
                         "jockey_code": entered["jockey_code"], "trainer_code": entered["trainer_code"], "carried": pd.to_numeric(entered["weight_raw"], errors="coerce") / 10, "affiliation": entered["base_code"].map(SIDE).fillna("招待"), "abnormal": "0", "ran": True,
                         "weight_type": WEIGHT.get(race["weight_type"], ""), "side": "N"})
    return rows.reset_index(drop=True)


def card_of(race_id: str, end: str, odds: pd.DataFrame | None = None, sold: tuple[str, ...] = PLANNED) -> Card:
    """``end`` より前の過去走と出馬表から Card を作る。``odds`` は horse_no・win・place_low（無ければオッズなし）。"""
    rows = entry_rows(race_id)
    table = pd.concat([c02_ratings.load(end), rows], ignore_index=True)
    features = c03_features.build(c02_ratings.rate(table))
    year = int(race_id[:4])
    known = pd.read_parquet(g.DATA / "features.parquet")
    known = known[known["race_date"] < f"{year}-01-01"]
    date = rows["race_date"].iloc[0]
    own = c04_ability.predict_year(pd.concat([known, features[features["race_id"] == race_id]], ignore_index=True), f"{year}-01-01", f"{int(date[:4]) + 1}-01-01")
    horses = rows[["horse_no", "frame_no"]].rename(columns={"frame_no": "frame"}).merge(own[["horse_no", "is_jra", "p_own"]], on="horse_no", how="left")
    horses = horses.assign(win=float("nan"), place_low=float("nan")) if odds is None else horses.merge(odds, on="horse_no", how="left")
    return Card(race_id, horses, sold, params_for(year), odds is not None)


def main() -> None:
    common.lower_priority()
    card = card_of(sys.argv[1], g.RESEARCH_END)
    made = strategy.decide(card, 1000)
    print("検査:", decision.problems(made, g_cards.frames(card), card.sold) or "問題なし")
    print("印:", made.marks)
    print("買い目:", made.bets, made.kind, "推奨度", made.confidence)
    print("\n".join(made.reasons))


if __name__ == "__main__":
    main()
