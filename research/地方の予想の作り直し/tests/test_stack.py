"""買う時刻の情報の足し合わせ（重みの決め方・前の月だけで学ぶこと）を、架空の値で確かめる。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from 地方の予想の作り直し.analysis import a21_softmax
from 地方の予想の作り直し.analysis import a40_stack as stack


def races(dates: list[str], good: str, seed: int) -> pd.DataFrame:
    """3頭のレース。勝ち馬は ``good`` の列の確率どおりに決まり、もう片方の予想は五分五分（情報なし）。"""
    rng = np.random.default_rng(seed)
    rows = []
    for index, date in enumerate(dates):
        p = np.array([0.7, 0.2, 0.1])
        winner = rng.choice(3, p=p)
        for no in range(3):
            row = {"race_id": f"{index:05d}", "race_date": date, "ran": True, "won": int(no == winner), "pw_tr": 1 / 3, "pw_full": 1 / 3, "m_prob": 1 / 3, "m_move10": np.nan, "m_move45": 0.0}
            rows.append(row | {good: p[no]})
    return pd.DataFrame(rows)


def test_情報のある予想に重みが寄る():
    table = races(["2024-07-01"] * 3000, "pw_full", 1)
    x = stack.materials(table)[["x_tr", "x_full"]].to_numpy()
    weight = stack.fit_weights(x, table["won"].to_numpy(dtype=float), a21_softmax.race_starts(table["race_id"]))
    assert weight[1] == pytest.approx(1.0, abs=0.12)


def test_始めの月は元の予想のままで_後の月の結果を変えても前の月の確率は変わらない():
    dates = [f"2024-{month:02d}-10" for month in range(7, 13) for _ in range(60)]
    table = races(dates, "pw_full", 2)
    first, weights = stack.stacked(table, ["x_tr", "x_full"])
    early = (table["race_date"] < "2024-10-01").to_numpy()
    assert first[early] == pytest.approx(table.loc[early, "pw_tr"].to_numpy())
    assert weights["月"].tolist() == ["2024-10", "2024-11", "2024-12"]
    changed = table.copy()
    last = changed["race_date"] >= "2024-12-01"
    changed.loc[last, "won"] = np.tile([0, 0, 1], int(last.sum()) // 3)
    second, _ = stack.stacked(changed, ["x_tr", "x_full"])
    assert second == pytest.approx(first)          # 12 月の結果は、12 月までのどの確率にも入らない
