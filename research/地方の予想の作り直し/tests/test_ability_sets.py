"""能力の予想の種類を増やす比べの部品（組の作り方・勝ち馬の対数尤度・差の大きさ）を、架空の値で確かめる。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from 地方の予想の作り直し.analysis import a39_ability_sets as ability_sets


def test_組は_今のままと1種類ずつと全部():
    assert ability_sets.sets(["rank", "xgb"]) == {"今の3種類": [], "＋順位学習": ["rank"], "＋XGBoost": ["xgb"], "＋全部": ["rank", "xgb"]}
    assert "＋全部" not in ability_sets.sets(["rank"])


def test_勝ち馬に付けた確率の対数を_レースごとに返す():
    part = pd.DataFrame({"race_id": ["a", "a", "b", "b"], "won": [1, 0, 0, 1], "m_log_prob": np.log([0.5, 0.5, 0.8, 0.2])})
    logs = ability_sets.winner_log(part, np.array([np.log(3.0), 0.0, 0.0, 0.0]))
    assert logs["a"] == pytest.approx(np.log(0.75))
    assert logs["b"] == pytest.approx(np.log(0.2))


def test_差は_レースごとの差の平均と_標準誤差との比():
    base = pd.Series([0.0, 0.0, 0.0, 0.0], index=list("abcd"))
    mean, ratio = ability_sets.gain(pd.Series([1.0, 1.0, 3.0, 3.0], index=list("abcd")), base)
    assert mean == pytest.approx(2.0)
    assert ratio == pytest.approx(2.0 / (np.std([1, 1, 3, 3], ddof=1) / 2))
    assert ability_sets.gain(base, base) == (0.0, 0.0)
