"""予想の点数・買う時刻のオッズ・見積もりの指数を読んで、RaceView の並びにする（比べる・確かめる・仕上げの、どの段でも使う）。"""

from __future__ import annotations

import json

import here
import base
import market
import money
import numpy as np
import pandas as pd
import race_view
from quick import Fast

FACTS = ["distance_m", "field_size", "s_front3", "s_led5", "entropy", "top_share", "s_placed_mean", "day_fav_win", "day_pop", "day_c4", "day_races"]


def scores_of(name: str, minutes: int, rows: pd.DataFrame) -> pd.DataFrame:
    """予想の点数。「市場」は単勝の割合そのまま。＋でつなぐと点数の平均（例: 足し算-高知の全部+全材料）。"""
    if name == "市場":
        return pd.DataFrame({"race_id": rows["race_id"], "horse_no": rows["horse_no"], **{f"s{stage}": rows["lm"] for stage in (1, 2, 3)}})
    if name == "今の方式":
        now = pd.read_parquet(here.DATA / f"current-K{minutes}.parquet")
        return pd.DataFrame({"race_id": now["race_id"], "horse_no": now["horse_no"], "s1": np.log(now["win_probability"].clip(1e-4)), **{f"s{stage}": np.log(now["top3_probability"].clip(1e-4)) for stage in (2, 3)}})
    parts = [scores_of(part, minutes, rows).set_index(["race_id", "horse_no"]) for part in name.split("+")] if "+" in name else []
    if parts:
        return (sum(parts) / len(parts)).reset_index()
    return pd.read_parquet(here.DATA / f"scores-{name}-K{minutes}.parquet")


#: 成績を分けて出す3つの部分。作る期間は、買う時刻のオッズのあるレースと、確定オッズで数えた参考を混ぜない。
PARTS = ("作る", "作る（確定・参考）", "選ぶ")


def part_of(table: pd.DataFrame) -> np.ndarray:
    return np.where(table["period"] == "選ぶ", "選ぶ", np.where(table["source"] == market.LIVE, "作る", "作る（確定・参考）"))


class Lab:
    """1つの時刻の、作る＋選ぶの全ファイナル。"""

    def __init__(self, minutes: int = 14) -> None:
        self.minutes = minutes
        self.rows = market.finals(pd.read_parquet(here.table_file()), minutes)
        self.powers = {int(year): {ticket: np.array(value) for ticket, value in found.items()} for year, found in json.loads((here.DATA / f"price-K{minutes}.json").read_text(encoding="utf-8")).items()}
        races = self.rows.groupby("race_id").agg(date=("race_date", "first"), source=("source", "first"))
        self.races = races.assign(period=np.where(here.is_make(races["date"]), "作る", "選ぶ"))
        sold = pd.read_parquet(base.DATA / "sold.parquet", filters=[("race_id", "in", list(races.index))])
        self.sold = sold[sold["sold"] == 1].groupby("race_id")["ticket"].agg(set).to_dict()
        self.book = money.Book.read()
        self.fast = Fast.of(self.book, set(races.index))

    def views(self, name: str) -> list[race_view.RaceView]:
        return race_view.views(self.rows, scores_of(name, self.minutes, self.rows), self.powers, self.sold, FACTS)

    def run(self, views: list[race_view.RaceView], form) -> pd.DataFrame:
        """``form(view) -> 買い目`` を全レースに当てて、レースごとの買った額・払戻・点数を返す。"""
        table = pd.DataFrame([(view.race_id, *self.fast.one(view.race_id, form(view))) for view in views], columns=["race_id", "stake", "back", "points"]).set_index("race_id")
        out = table.join(self.races)
        return out.assign(part=part_of(out))
