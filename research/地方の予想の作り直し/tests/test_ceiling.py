"""上限の見積もりの部品（馬番で引く表・帯ごとの集計・式の当てはめ）を、架空の値で確かめる。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from 地方の予想の作り直し.analysis import a27_combo_ceiling as ceiling
from 地方の予想の作り直し.analysis import a28_value_model as value
from 地方の予想の作り直し.analysis import a29_combo_blend as blend


def test_順番のある券種の表は_並びどおりにだけ引ける():
    table = ceiling.dense(np.array([[1, 2, 0], [2, 1, 0]]), np.array([5.0, 9.0]), 2, ordered=True)
    assert table[1, 2] == 5.0 and table[2, 1] == 9.0
    assert table[1, 3] == 0.0


def test_順不同の券種の表は_どの並びで引いても同じ値():
    pair = ceiling.dense(np.array([[3, 7, 0]]), np.array([12.5]), 2, ordered=False)
    assert pair[3, 7] == 12.5 and pair[7, 3] == 12.5
    trio = ceiling.dense(np.array([[2, 5, 9]]), np.array([40.0]), 3, ordered=False)
    assert {trio[a, b, c] for a, b, c in ((2, 5, 9), (2, 9, 5), (5, 2, 9), (5, 9, 2), (9, 2, 5), (9, 5, 2))} == {40.0}
    assert trio[2, 5, 8] == 0.0


def test_券種ごとの表は_組の確率の合計が合う():
    exacta, trifecta = ceiling.combo.order_probabilities(np.array([0.4, 0.3, 0.2, 0.1]), 0.8, 0.6)
    assert ceiling.ticket_table("馬単", exacta, trifecta).sum() == pytest.approx(1.0)
    assert np.triu(ceiling.ticket_table("馬連", exacta, trifecta), 1).sum() == pytest.approx(1.0)
    assert ceiling.ticket_table("3連単", exacta, trifecta).sum() == pytest.approx(1.0)
    assert ceiling.ticket_table("3連複", exacta, trifecta)[0, 1, 2] == pytest.approx(trifecta[[0, 0, 1, 1, 2, 2], [1, 2, 0, 2, 0, 1], [2, 1, 2, 0, 1, 0]].sum())
    assert np.triu(ceiling.ticket_table("ワイド", exacta, trifecta), 1).sum() == pytest.approx(3.0)          # 3着以内の2頭の組は、1レースに3つ


def test_帯ごとの集計は_点数と的中と上位5件を除いた回収率を出す():
    tally = ceiling.Tally()
    paid = np.array([0.0, 0.0, 10.0, 0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    tally.add("馬連", 0, "odds", np.zeros(10, dtype=int), paid, 2)
    row = tally.rows("馬連", "odds", ["帯A", "帯B"])[0]
    assert row[:5] == ["帯A", "10", "70.00%", "370.0%", "100.0%"]          # 上位5件（10・7・6・5・4）を除くと、残り 5 点で払戻 5
    assert tally.rows("馬連", "odds", ["帯A", "帯B"])[1][1] == "－"


def test_式の当てはめは_作ったときの係数に戻る():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(40000, 2))
    truth = np.array([-1.0, 0.8, -0.5])
    y = (rng.random(40000) < 1.0 / (1.0 + np.exp(-(truth[0] + x @ truth[1:])))).astype(float)
    weight = blend.fit_logistic(x, y)
    assert weight == pytest.approx(truth, abs=0.05)
    assert blend.log_loss(blend.predict(x, weight), y) < blend.log_loss(np.full(len(y), y.mean()), y)


def test_見込みがいちばん高い馬を1頭選び_出走しなかった馬は除く():
    table = pd.DataFrame({"race_id": ["a", "a", "a", "b", "b"], "pw": [0.5, 0.3, 0.02, 0.6, 0.4], "ev": [0.9, 1.3, 5.0, 1.1, 1.4], "ran": [True, True, True, True, False],
                          "win_payout": [0.0, 450.0, 0.0, 180.0, 0.0]})
    chosen = value.picks(table, "ev")
    assert list(chosen["race_id"]) == ["a"]          # b は、いちばん高い馬が出走しなかった（返還）ので買わない
    assert chosen["paid"].iloc[0] == 4.5          # 勝つ確率が下限に届かない馬（見込み 5.0）は選ばない
    assert value.summary(chosen)[:3] == ["1", "100.0%", "450.0%"]
