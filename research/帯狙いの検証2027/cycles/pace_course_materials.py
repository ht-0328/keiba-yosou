"""展開と脚質・コースの組み合わせの材料を作る。使うのは、その日より前のレースの結果と、今日の出走馬の近走だけ。

- 馬の側: 序盤の位置の見立て（近5走の最初のコーナーの位置）・ペースが速かった走と遅かった走での着順の差（展開の向き不向き）。
- コースの側: 同じ競馬場・芝ダ・距離で、前にいた馬・内の馬が市場の見立てよりどれだけ来たか（その日より前の全部のレース）。
- 今日の相手: 前に行きそうな馬の数・自分より前に行きそうな馬の数・先行争いの厳しさ。掛け算（コース × 自分の位置、展開 × 向き）も作る。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .material_parts import earlier_mean, field_rank, recent_mean, sum_before

COLUMNS = ("序盤の位置の見立て", "序盤の位置の見立て_順位", "自分より前に行く馬の数", "前に行く馬の数", "先行争いの厳しさ", "いちばん前の馬との差", "速いペースでの着順",
           "遅いペースでの着順", "速いペース向き", "前にいた走での着順", "後ろにいた走での着順", "コースの前有利", "コースの内有利", "コースの前有利×前さ",
           "コースの内有利×内さ", "先行争い×速いペース向き", "前に行く馬の割合")
_FRONT, _BACK = 1.0 / 3.0, 2.0 / 3.0
#: 前に行きそうな馬と数える、序盤の位置の見立ての上限。
_LEADERS = 0.25


def pace_course_materials(runs: pd.DataFrame) -> pd.DataFrame:
    """``runs`` は ``material_runs.prepared`` の形。返す表は ``runs`` と同じ行の並びで、列は ``COLUMNS``。"""
    frame = runs.copy()
    course = ["venue_code", "surface", "distance_m"]
    race = frame.drop_duplicates("race_id")[["race_id", "date", *course, "first3f"]].copy()
    race["fast"] = earlier_mean(race, course, "first3f") - race["first3f"]
    frame["fast"] = frame["race_id"].map(race.set_index("race_id")["fast"])
    out = pd.DataFrame(index=frame.index)
    out["序盤の位置の見立て"] = recent_mean(frame, "x_early", 5)
    frame["expected_early"] = out["序盤の位置の見立て"]
    out["序盤の位置の見立て_順位"] = field_rank(frame, "expected_early")
    out["自分より前に行く馬の数"] = out["序盤の位置の見立て_順位"] - 1.0
    grouped = frame.groupby("race_id", sort=False)["expected_early"]
    leaders = (frame["expected_early"] < _LEADERS).astype(float).where(frame["expected_early"].notna())
    out["前に行く馬の数"] = leaders.groupby(frame["race_id"], sort=False).transform("sum")
    early_rank = field_rank(frame, "expected_early")
    front_three = frame["expected_early"].where(early_rank <= 3)
    out["先行争いの厳しさ"] = 0.5 - front_three.groupby(frame["race_id"], sort=False).transform("mean")
    out["いちばん前の馬との差"] = frame["expected_early"] - grouped.transform("min")
    out["速いペースでの着順"] = _past_mean(frame, "rel_finish", frame["fast"] > 0)
    out["遅いペースでの着順"] = _past_mean(frame, "rel_finish", frame["fast"] <= 0)
    out["速いペース向き"] = out["遅いペースでの着順"] - out["速いペースでの着順"]
    out["前にいた走での着順"] = _past_mean(frame, "rel_finish", frame["x_early"] < _FRONT)
    out["後ろにいた走での着順"] = _past_mean(frame, "rel_finish", frame["x_early"] > _BACK)
    out["コースの前有利"] = earlier_mean(frame, course, "res", (frame["x_front"] < _FRONT).to_numpy()) - earlier_mean(frame, course, "res", (frame["x_front"] > _BACK).to_numpy())
    out["コースの内有利"] = earlier_mean(frame, course, "res", (frame["x_in"] < _FRONT).to_numpy()) - earlier_mean(frame, course, "res", (frame["x_in"] > _BACK).to_numpy())
    out["コースの前有利×前さ"] = out["コースの前有利"] * (0.5 - recent_mean(frame, "x_front", 5))
    out["コースの内有利×内さ"] = out["コースの内有利"] * (0.5 - frame["x_in"])
    out["先行争い×速いペース向き"] = out["先行争いの厳しさ"] * out["速いペース向き"]
    out["前に行く馬の割合"] = out["前に行く馬の数"] / frame.groupby("race_id", sort=False)["horse_no"].transform("size")
    return out[list(COLUMNS)]


def _past_mean(frame: pd.DataFrame, value: str, mask: pd.Series) -> np.ndarray:
    """同じ馬の、その走より前の走のうち ``mask`` の走の ``value`` の平均（2走に満たなければ NaN）。"""
    used = (mask & frame[value].notna()).to_numpy()
    total = pd.Series(np.where(used, frame[value].to_numpy(dtype=float, na_value=0.0), 0.0), index=frame.index)
    count = pd.Series(used.astype(float), index=frame.index)
    horse = frame["horse_id"]
    total_before, count_before = sum_before(total, horse), sum_before(count, horse)
    return (total_before / count_before.where(count_before >= 2)).to_numpy()
