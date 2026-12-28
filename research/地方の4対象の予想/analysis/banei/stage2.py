"""買う時刻の2段目: 締め切りの単勝の割合の見込み（m）と、着順の確率（1着の段・2着の段・3着の段）。2着・3着の段には、馬番が隣どうしの馬が続けて来やすい分も入れる。

- 出発点の重み（まだ学べるレースが少ない月に寄せる先）: 締め切りの見込みは「買う時刻の市場 5・材料から見た世間の見立て 5」、
  着順は「締め切りの見込み 5・独自予想 5」。月が進むほど、過去のレースで決めた重みに近づく。
- 月 M のレースは、M の 1 日より前のレースだけで決めた重みを使う。
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import ability
import linear

SCORES = ("a1", "a23", "crowd", "f1", "f23")
RIDGE_CHOICE, RIDGE_MEAN = 40.0, 200.0
#: 形ごとの入力の列と、出発点の重み。
DRIFT = {"now": 0.5, "crowd": 0.5, "a1": 0.0, "place_gap": 0.0, "move": 0.0}
FIRST = {"close": 0.5, "a1": 0.5, "crowd": 0.0, "f1": 0.0}
SECOND = {"close": 0.5, "a23": 0.5, "crowd": 0.0, "f23": 0.0, "near": 1.0}
#: オッズを使わない形（世間の見立てと独自予想だけ）。
FIRST_BLIND = {"a1": 0.7, "crowd": 0.3, "f1": 0.0}
SECOND_BLIND = {"a23": 0.7, "crowd": 0.3, "f23": 0.0, "near": 1.0}
#: 乾いた馬場（水分がこの値より少ない）では、隣どうしの来やすさが弱い。
DRY = 1.5
NEAR_FILE = Path(__file__).resolve().parents[4] / "reports" / "地方の4対象の予想" / "banei" / "data" / "near.json"


@lru_cache(maxsize=1)
def near_values() -> dict[str, dict[str, list[float]]]:
    """段 → 馬場 → 馬番の差 1・2・3 の上乗せ（n18_near.py が 2016〜2023 年で決めた値）。"""
    return json.loads(NEAR_FILE.read_text(encoding="utf-8"))


def with_distance(rows: pd.DataFrame, table: pd.DataFrame, place: int) -> pd.DataFrame:
    """2着・3着の段の行に、もう決まった着順の馬との馬番の差が 1・2・3 の頭数（near1〜near3）を足す。"""
    known = [table[(table["place"] == at) & (table["abnormal"] == 0)].drop_duplicates("race_id").set_index("race_id")["horse_no"] for at in range(1, place)]
    gaps = [(rows["horse_no"] - rows["race_id"].map(number)).abs() for number in known]
    return rows.assign(**{f"near{distance}": sum((gap == distance).astype(float) for gap in gaps) for distance in (1, 2, 3)})


def near_of(water: pd.Series, place: int) -> np.ndarray:
    """馬ごと（行ごと）の、馬番の差 1・2・3 の上乗せ。"""
    values = near_values()[str(place)]
    return np.where((water < DRY).to_numpy()[:, None], values["乾いた馬場"], values["ふつう"])


def centred(table: pd.DataFrame, column: str) -> pd.Series:
    return table[column] - table.groupby("race_id")[column].transform("mean")


def log_share(table: pd.DataFrame, column: str) -> pd.Series:
    """オッズの列 → レースの中の割合の対数。"""
    back = 1 / table[column]
    return np.log((back / back.groupby(table["race_id"]).transform("sum")).clip(lower=1e-4))


def prepare(table: pd.DataFrame) -> pd.DataFrame:
    """``table``: race_id・horse_no・date・win（買う時刻の単勝）・place_low・place_high・win_before（30 分前の単勝。無ければ同じ値）と SCORES。レースの順に並べて返す。"""
    out = table.sort_values(["date", "race_id", "horse_no"], kind="stable").reset_index(drop=True)
    out["now"] = log_share(out, "win")
    middle = (out["place_low"] + out["place_high"]) / 2
    out["place_gap"] = -np.log(middle.where(middle > 0)).fillna(-1.0)
    out["move"] = out["now"] - log_share(out.assign(win_before=out["win_before"].fillna(out["win"])), "win_before")
    for column in ("now", "place_gap", "move", *SCORES):
        out[column] = centred(out, column)
    out["place_gap"] = out["place_gap"] - 0.5 * out["now"]
    return out


class Stage2:
    """1つの月に使う重みの組。"""

    def __init__(self, blind: bool = False) -> None:
        self.first, self.second = (FIRST_BLIND, SECOND_BLIND) if blind else (FIRST, SECOND)
        self.drift = np.array(list(DRIFT.values()))
        self.weights = {place: np.array(list(plan.values())) for place, plan in ((1, self.first), (2, self.second), (3, self.second))}

    def fit(self, past: pd.DataFrame) -> "Stage2":
        """``past`` は prepare 済みの表に、place・abnormal・final_share（確定の単勝の割合の対数。中心をそろえたもの）を足したもの。"""
        if past.empty:
            return self
        known = past[past["final_share"].notna()]
        self.drift = linear.fit_mean(known[list(DRIFT)].to_numpy(), known["final_share"].to_numpy(), self.drift, RIDGE_MEAN)
        past = past.assign(close=past[list(DRIFT)].to_numpy() @ self.drift)
        for place in (1, 2, 3):
            plan = self.first if place == 1 else self.second
            rows = ability.stages(past, (place,))
            if place > 1:
                rows = with_distance(rows, past, place)
                rows["near"] = (rows[["near1", "near2", "near3"]].to_numpy() * near_of(rows["water"], place)).sum(axis=1)
            self.weights[place] = linear.fit_choice(rows[list(plan)].to_numpy(), rows["y"].to_numpy(), ability.starts_of(rows["race_id"].to_numpy()), self.weights[place], RIDGE_CHOICE)
        return self

    def apply(self, table: pd.DataFrame) -> pd.DataFrame:
        """m（締め切りの単勝の割合の見込み）と、段ごとの点数 s1・s2・s3 を足す。"""
        out = table.assign(close=table[list(DRIFT)].to_numpy() @ self.drift)
        starts = ability.starts_of(out["race_id"].to_numpy())
        out["m"] = ability.softmax(out["close"].to_numpy(), starts)
        for place in (1, 2, 3):
            plan = self.first if place == 1 else self.second
            names = [name for name in plan if name != "near"]
            out[f"s{place}"] = out[names].to_numpy() @ self.weights[place][:len(names)]
            if place > 1:
                out[[f"n{place}{distance}" for distance in (1, 2, 3)]] = near_of(out["water"], place) * self.weights[place][-1]
        out["p"] = ability.softmax(out["s1"].to_numpy(), starts)
        return out


NEAR_COLUMNS = [f"n{place}{distance}" for place in (2, 3) for distance in (1, 2, 3)]


def order_table(s1: np.ndarray, s2: np.ndarray, s3: np.ndarray, numbers: np.ndarray | None = None, near2: np.ndarray | None = None, near3: np.ndarray | None = None) -> np.ndarray:
    """段ごとの点数から、(1着・2着・3着) の表。2着は1着の馬を除いた残り、3着は2頭を除いた残りから選ぶ。

    ``near2``・``near3`` は、馬番の差 1・2・3 の馬に足す点数（2着は1着の馬との差、3着は1着・2着の馬との差の両方）。
    """
    count = len(s1)
    bonus2, bonus3 = np.zeros((count, count)), np.zeros((count, count))
    if numbers is not None:
        gap = np.abs(numbers[:, None] - numbers[None, :])
        for distance in (1, 2, 3):
            bonus2 += (gap == distance) * near2[distance - 1]
            bonus3 += (gap == distance) * near3[distance - 1]
    first = np.exp(s1 - s1.max())
    second = np.exp((s2 - s2.max())[None, :] + bonus2)
    np.fill_diagonal(second, 0.0)
    third = np.exp((s3 - s3.max())[None, None, :] + bonus3[:, None, :] + bonus3[None, :, :])
    index = np.arange(count)
    third[index, :, index] = third[:, index, index] = 0.0
    second = second / np.clip(second.sum(axis=1, keepdims=True), 1e-12, None)
    third = third / np.clip(third.sum(axis=2, keepdims=True), 1e-12, None)
    out = (first / first.sum())[:, None, None] * second[:, :, None] * third
    out[index, index, :] = 0.0
    return out / out.sum()


def order_of(horses: pd.DataFrame) -> np.ndarray:
    """apply を通した1レースの馬の表から、着順の表。"""
    row = horses.iloc[0]
    return order_table(*[horses[name].to_numpy(dtype=float) for name in ("s1", "s2", "s3")], horses["horse_no"].to_numpy(dtype=int), row[NEAR_COLUMNS[:3]].to_numpy(dtype=float), row[NEAR_COLUMNS[3:]].to_numpy(dtype=float))
