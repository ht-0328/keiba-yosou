"""買う時刻の断面（単勝と、複勝の下限）を、レースごとに読む部品。

決めた方式の表は、断面が古いレースと、あとで除外になった馬を落とす。改善の案は、どちらも買う時刻に見えていたとおりに扱うため、ここから読み直す。
"""

from __future__ import annotations

from dataclasses import dataclass

import here  # noqa: F401
import base
import odds
import pandas as pd


@dataclass(frozen=True)
class Snapshot:
    age: float                                  # 断面が、買う時刻より何分前に発表されたものか
    horses: dict[int, tuple[float, float]]      # 馬番 → （単勝・複勝の下限）
    frames: dict[int, int]                      # 馬番 → 枠番（出馬表の全馬）

    @property
    def stale(self) -> bool:
        return self.age > base.STALE_MINUTES


def read(minutes: int, races: pd.DataFrame) -> dict[str, Snapshot]:
    """``races``（1つの期間のレースの表）の、断面のあるレースの race_id → Snapshot。"""
    period = base.period_of(here.TARGET, races["date"].min())
    horses, _, heads = odds.live(here.TARGET, period, minutes, keep_stale=True)
    horses = horses[horses["win"] > 0]
    entries = odds.entries(here.TARGET, period)
    frames = {race: dict(zip(part["horse_no"].astype(int), part["frame"].astype(int))) for race, part in entries.groupby("race_id")}
    ages = dict(zip(heads["race_id"], heads["age"]))
    return {race: Snapshot(float(ages[race]), {int(number): (float(win), float(low)) for number, win, low in zip(part["horse_no"], part["win"], part["place_low"])}, frames.get(race, {})) for race, part in horses.groupby("race_id")}
