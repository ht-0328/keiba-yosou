"""BaneiFeatureBuilder（ばんえいの材料）のテスト: 当てるレースの結果を変えても、材料が1桁も動かないこと。表は架空。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ばんえいの予想.banei_feature_builder import BaneiFeatureBuilder


def _runs(days: int = 40, seed: int = 0) -> pd.DataFrame:
    """作り物の出走の表（1日 4 レース・8 頭立て。同じ馬は1日に1回だけ走る）。最後の日は、そりの重さの傾きを決める期間（2018年まで）より後。"""
    rng, rows = np.random.default_rng(seed), []
    for day in range(days):
        date = pd.Timestamp("2018-07-01") + pd.Timedelta(days=7 * day)
        pool = rng.permutation(60)
        for race in range(1, 5):
            order = rng.permutation(8) + 1
            for at, horse in enumerate(pool[8 * (race - 1):8 * race]):
                rows.append({"rid": f"{date:%Y%m%d}{race:02d}", "date": date, "race_no": race, "umaban": at + 1, "hid": f"h{horse:02d}", "jockey": f"j{rng.integers(8)}", "trainer": f"t{horse % 5}",
                             "sex": "1", "age": 4.0, "load": 600.0 + 10 * rng.integers(10), "bw": 900.0 + 10 * rng.integers(20), "bw_change": float(rng.integers(-9, 10)), "abnormal": 0,
                             "finish": float(order[at]), "time": 100.0 + 3.7 * order[at], "win_odds": float(1 + rng.integers(1, 30)), "pop": float(at + 1), "water": 1.0 + 0.3 * rng.integers(8),
                             "weather": 1.0, "prize1": 2700.0, "kind": "05", "grade": "", "weight_rule": "8"})
    return pd.DataFrame(rows)


def test_当てるレースの結果を変えても_材料は1桁も動かない() -> None:
    runs = _runs()
    last_day = runs["date"].max()
    target = (runs["date"] == last_day) & (runs["race_no"] == 4)
    changed = runs.copy()
    changed.loc[target, ["finish", "time", "win_odds", "pop"]] = [8.0, 311.3, 99.0, 9.0]
    left, right = (BaneiFeatureBuilder().build(table) for table in (runs, changed))
    rows = (left["date"] == last_day) & (left["race_no"] == 4)
    names = BaneiFeatureBuilder.names()
    pd.testing.assert_frame_equal(left.loc[rows, names], right.loc[rows, names], check_exact=True)


def test_馬場の軽い重いごとの平均は_前の走だけの平均になる() -> None:
    runs = _runs()
    built = BaneiFeatureBuilder().build(runs)
    horse = built[built["hid"] == built["hid"].iloc[-1]].sort_values(["date", "race_no"])
    last, before = horse.iloc[-1], horse.iloc[:-1]
    wet = before[before["water"] >= 2.0]
    assert last["n_wet"] == len(wet)
    assert np.isclose(last["fin_ratio_wet"], wet["fin_ratio"].mean())
