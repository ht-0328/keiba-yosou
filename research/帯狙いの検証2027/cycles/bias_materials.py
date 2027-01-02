"""当日の馬場の傾向（内外・前後）と馬場状態の変化の材料を作る。使うのは、同じ競馬場・同じ芝ダの、結果がもう出ているレースだけ。

- 今日の傾向: 同じ日の先のレース（発走が ``KNOWN_MINUTES`` 分より前）で、3着以内 − 市場から見た確率 を、馬番の位置・4コーナーの位置に回帰した傾き。
- 前の開催日の傾向: 同じ競馬場・同じ芝ダの、8日以内のいちばん近い前の日の全部のレースから同じ傾き。
- 馬の側: 馬番の位置と、近5走の4コーナーの位置の平均。傾きとの掛け算（傾向との相性）も作る。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .material_parts import earlier_mean, recent_mean, slope
from .material_runs import KNOWN_MINUTES

COLUMNS = ("今日_本数", "今日_内の傾き", "今日_前の傾き", "今日_3着内の内さ", "今日_3着内の前さ", "今日_勝ち馬の前さ", "今日_上がりの出方", "今日_序盤の出方",
           "今日_直前の馬場状態", "今日_馬場状態の変化", "前の日_内の傾き", "前の日_前の傾き", "前の日_最後の馬場状態", "前の日からの馬場状態の変化",
           "自分の内さ", "自分の前さの見立て", "今日の内の傾き×内さ", "今日の前の傾き×前さ", "前の日の内の傾き×内さ", "前の日の前の傾き×前さ")
_PRIOR_DAYS = 8


def bias_materials(runs: pd.DataFrame) -> pd.DataFrame:
    """``runs`` は ``material_runs.prepared`` の形。返す表は ``runs`` と同じ行の並びで、列は ``COLUMNS``。"""
    frame = runs.copy()
    race = frame.drop_duplicates("race_id")[["race_id", "date", "when", "venue_code", "surface", "distance_m", "last3f_race", "first3f", "condition_order"]].copy()
    course = ["venue_code", "surface", "distance_m"]
    race["late_gap"] = race["last3f_race"] - earlier_mean(race, course, "last3f_race")
    race["early_gap"] = race["first3f"] - earlier_mean(race, course, "first3f")
    table = _race_tables(frame, race)
    out = frame[["race_id"]].merge(table, on="race_id", how="left")
    out.index = frame.index
    out["自分の内さ"] = 0.5 - frame["x_in"]
    out["自分の前さの見立て"] = 0.5 - recent_mean(frame, "x_front", 5)
    for day, axis, own in (("今日", "内", "自分の内さ"), ("今日", "前", "自分の前さの見立て"), ("前の日", "内", "自分の内さ"), ("前の日", "前", "自分の前さの見立て")):
        out[f"{day}の{axis}の傾き×{axis}さ"] = -out[f"{day}_{axis}の傾き"] * out[own]
    return out[list(COLUMNS)]


def _race_tables(frame: pd.DataFrame, race: pd.DataFrame) -> pd.DataFrame:
    """レースごとの、今日の傾向・前の開催日の傾向・馬場状態の変化（列は ``COLUMNS`` の前の 14個と ``race_id``）。"""
    rows_of = {race_id: index.to_numpy() for race_id, index in frame.groupby("race_id", sort=False).groups.items()}
    x_in, x_front, res, placed, finish = (frame[name].to_numpy(dtype=float, na_value=np.nan) for name in ("x_in", "x_front", "res", "placed", "finish"))
    records = []
    for _, group in race.groupby(["venue_code", "surface"], sort=False):
        group = group.sort_values("when")
        days = {day: part for day, part in group.groupby("date", sort=True)}
        ordered = list(days)
        for number, day in enumerate(ordered):
            today = days[day]
            near = number > 0 and (day - ordered[number - 1]).days <= _PRIOR_DAYS
            prior = days[ordered[number - 1]] if near else today.iloc[:0]
            prior_rows = np.concatenate([rows_of[race_id] for race_id in prior["race_id"]]) if len(prior) else np.zeros(0, dtype=int)
            prior_in, prior_front = slope(x_in[prior_rows], res[prior_rows]), slope(x_front[prior_rows], res[prior_rows])
            prior_condition = _last_known(prior["condition_order"].to_numpy(dtype=float))
            ids, whens = today["race_id"].to_list(), today["when"].to_numpy()
            settled = np.array([bool(np.isfinite(finish[rows_of[race_id]]).any()) for race_id in ids])
            late_gap, early_gap, condition = (today[name].to_numpy(dtype=float) for name in ("late_gap", "early_gap", "condition_order"))
            for position, race_id in enumerate(ids):
                known = settled & (whens <= whens[position] - np.timedelta64(KNOWN_MINUTES, "m"))
                rows = np.concatenate([rows_of[ids[index]] for index in np.flatnonzero(known)]) if known.any() else np.zeros(0, dtype=int)
                top, won = rows[placed[rows] == 1], rows[finish[rows] == 1]
                latest = _last_known(condition[known])
                records.append({
                    "race_id": race_id, "今日_本数": float(known.sum()), "今日_内の傾き": slope(x_in[rows], res[rows]), "今日_前の傾き": slope(x_front[rows], res[rows]),
                    "今日_3着内の内さ": _mean(0.5 - x_in[top]), "今日_3着内の前さ": _mean(0.5 - x_front[top]), "今日_勝ち馬の前さ": _mean(0.5 - x_front[won]),
                    "今日_上がりの出方": _mean(late_gap[known]), "今日_序盤の出方": _mean(early_gap[known]),
                    "今日_直前の馬場状態": latest, "今日_馬場状態の変化": latest - _first_known(condition[known]), "前の日_内の傾き": prior_in, "前の日_前の傾き": prior_front,
                    "前の日_最後の馬場状態": prior_condition, "前の日からの馬場状態の変化": latest - prior_condition})
    return pd.DataFrame(records)


def _mean(values: np.ndarray) -> float:
    known = values[np.isfinite(values)]
    return float(known.mean()) if len(known) else float("nan")


def _last_known(values: np.ndarray) -> float:
    known = values[np.isfinite(values)]
    return float(known[-1]) if len(known) else float("nan")


def _first_known(values: np.ndarray) -> float:
    known = values[np.isfinite(values)]
    return float(known[0]) if len(known) else float("nan")
