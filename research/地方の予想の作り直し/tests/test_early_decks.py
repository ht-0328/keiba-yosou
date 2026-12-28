"""2022〜2023 年の買う時刻の表（a52）と、馬連を使う市場の見方（a48）を、架空の値で確かめる。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from 地方の予想の作り直し.analysis import a48_quinella_transfer as quinella
from 地方の予想の作り直し.analysis import a52_early_decks as early
from 地方の予想の作り直し.tests.test_raw_odds import o1

POST = 630          # 10:30 発走


def clock(minute: int) -> str:
    return f"0105{minute // 60:02d}{minute % 60:02d}"


def test_買う時刻に要る断面だけを選び_発走後の値は入れない():
    found = [o1(clock(at)) for at in range(560, 640)] + [o1(clock(641), kubun="4"), o1(clock(642), kubun="5")]
    keep, count = early.needed(found, POST)
    times = [at for kind, at, _ in keep if kind == "1"]
    assert {618, 620, 613, 608, 598} <= set(times)          # 12 分前・10 分前と、12 分前の 5・10・20 分前
    assert max(times) == 620          # 10 分前より後の断面は渡さない
    assert [kind for kind, _, _ in keep if kind != "1"] == ["4", "5"]
    assert count == {10: 52, 12: 50}          # 発走 60 分前から買う時刻まで（10 分前は 51 個・12 分前は 49 個）と、いちばん最初の1つ


def test_最初の断面にオッズが無ければ_数にも最初にも入れない():
    found = [o1(clock(500), win="0000"), *[o1(clock(at)) for at in range(600, 621)]]
    keep, count = early.needed(found, POST)
    assert min(at for _, at, _ in keep) == 600
    assert count == {10: 21, 12: 19}


def test_馬連が無い馬のずれは0で_市場は単勝のまま():
    table = pd.DataFrame({"race_id": ["r"] * 3, "m_prob": [0.5, 0.3, 0.2]})
    table["m_log_prob"] = np.log(table["m_prob"])
    table["gap"] = quinella.gap(pd.Series([np.nan] * 3), table["m_prob"])
    assert (table["gap"] == 0).all()
    np.testing.assert_allclose(quinella.blended(table, np.array([1.0, 0.8]))["m_prob"], table["m_prob"])


def test_馬連で売れている馬は_市場の確率が上がる():
    table = pd.DataFrame({"race_id": ["r"] * 3, "m_prob": [0.5, 0.3, 0.2]})
    table["m_log_prob"] = np.log(table["m_prob"])
    table["gap"] = quinella.gap(pd.Series([0.5, 0.2, 0.3]), table["m_prob"])
    out = quinella.blended(table, np.array([1.0, 0.8]))
    assert out["m_prob"][2] > 0.2 > 0.0 and out["m_prob"][1] < 0.3
    assert abs(out["m_prob"].sum() - 1) < 1e-9
    assert list(out["m_rank"]) == [1.0, 3.0, 2.0] or list(out["m_rank"]) == [1.0, 2.0, 3.0]
    np.testing.assert_allclose(out["x_win_log"], table["m_log_prob"])
