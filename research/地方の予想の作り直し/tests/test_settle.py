"""買い目の精算（返還・同着・順不同の券種・上位の払戻を除いた回収率）を、架空の値で確かめる。"""

from __future__ import annotations

import pandas as pd
import pytest

from 地方の予想の作り直し.analysis import settle


def bets(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["race_id", "ticket", "a", "b", "c", "stake"])


def payouts(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["race_id", "ticket", "a", "b", "c", "payout"])


def universe(days: dict[str, str]) -> settle.Universe:
    return settle.Universe(pd.DataFrame({"race_id": list(days), "race_date": list(days.values())}))


def test_的中した買い目は払戻が賭け金に比例する():
    done = settle.settle(bets([("R1", "単勝", 3, 0, 0, 200), ("R1", "単勝", 4, 0, 0, 100)]), payouts([("R1", "単勝", 3, 0, 0, 450.0)]))
    assert done["paid"].tolist() == [900.0, 0.0]


def test_順不同の券種は馬番の並びが違っても的中になる():
    done = settle.settle(bets([("R1", "馬連", 7, 2, 0, 100), ("R1", "3連複", 9, 2, 7, 100), ("R1", "ワイド", 9, 7, 0, 100)]),
                         payouts([("R1", "馬連", 2, 7, 0, 1000.0), ("R1", "3連複", 2, 7, 9, 5000.0), ("R1", "ワイド", 7, 9, 0, 300.0)]))
    assert done["paid"].tolist() == [1000.0, 5000.0, 300.0]


def test_順番のある券種は並びが違えば外れ():
    done = settle.settle(bets([("R1", "馬単", 7, 2, 0, 100), ("R1", "3連単", 2, 9, 7, 100)]),
                         payouts([("R1", "馬単", 2, 7, 0, 1500.0), ("R1", "3連単", 2, 7, 9, 9000.0)]))
    assert done["paid"].tolist() == [0.0, 0.0]


def test_同着で的中の組が2つあれば_どちらも払戻になる():
    pay = payouts([("R1", "単勝", 1, 0, 0, 180.0), ("R1", "単勝", 5, 0, 0, 320.0), ("R1", "馬単", 1, 5, 0, 700.0), ("R1", "馬単", 5, 1, 0, 900.0)])
    done = settle.settle(bets([("R1", "単勝", 1, 0, 0, 100), ("R1", "単勝", 5, 0, 0, 100), ("R1", "馬単", 5, 1, 0, 100)]), pay)
    assert done["paid"].tolist() == [180.0, 320.0, 900.0]


def test_買ったあとに取消になった馬を含む買い目は返還で_買った額に入らない():
    refunds = pd.DataFrame({"race_id": ["R1"], "horse_no": [4]})
    done = settle.settle(bets([("R1", "単勝", 4, 0, 0, 100), ("R1", "3連単", 1, 4, 2, 100), ("R1", "馬連", 1, 2, 0, 100)]),
                         payouts([("R1", "馬連", 1, 2, 0, 800.0)]), refunds)
    assert done["refunded"].tolist() == [True, True, False]
    assert done["stake"].tolist() == [0.0, 0.0, 100.0]
    assert done["refunded_stake"].sum() == 200.0
    result = settle.summary(done, universe({"R1": "2026-01-01"}))
    assert result["購入額"] == 100.0 and result["回収率"] == 8.0 and result["返還の点数"] == 2.0


def test_枠連は枠番なので_同じ数字の馬が取消でも返還にしない():
    refunds = pd.DataFrame({"race_id": ["R1"], "horse_no": [3]})
    done = settle.settle(bets([("R1", "枠連", 5, 3, 0, 100)]), payouts([("R1", "枠連", 3, 5, 0, 600.0)]), refunds)
    assert not done["refunded"].any() and done["paid"].tolist() == [600.0]


def test_払戻の表に無いレースは外れとして数える():
    done = settle.settle(bets([("R9", "単勝", 1, 0, 0, 100)]), payouts([("R1", "単勝", 1, 0, 0, 200.0)]))
    assert done["paid"].tolist() == [0.0]


def test_買わないレースと買わない日も_購入率と日数に入る():
    days = {"R1": "2026-01-01", "R2": "2026-01-01", "R3": "2026-01-02", "R4": "2026-01-03"}
    done = settle.settle(bets([("R1", "単勝", 1, 0, 0, 100), ("R4", "単勝", 2, 0, 0, 100)]), payouts([("R4", "単勝", 2, 0, 0, 500.0)]))
    result = settle.summary(done, universe(days))
    assert result["対象レース"] == 4 and result["購入レース"] == 2 and result["購入率"] == 0.5
    assert result["開催日"] == 3 and result["買い目の無い日"] == 1 and result["最大連敗"] == 1
    assert result["回収率"] == 2.5 and result["レースの的中率"] == 0.5


def test_上位の払戻を除いた回収率は_買った額をそのままにして払戻だけ0にする():
    done = settle.settle(bets([("R1", "単勝", 1, 0, 0, 100), ("R2", "単勝", 1, 0, 0, 100), ("R3", "単勝", 1, 0, 0, 100), ("R4", "単勝", 1, 0, 0, 100)]),
                         payouts([("R1", "単勝", 1, 0, 0, 1000.0), ("R2", "単勝", 1, 0, 0, 200.0)]))
    bought = done[done["stake"] > 0]
    assert settle.without_top(bought, 1) == pytest.approx(200.0 / 400.0)
    assert settle.without_top(bought, 5) == 0.0


def test_回収率の幅は_毎日同じ成績なら1点に集まる():
    days = pd.DataFrame({"stake": [100.0] * 10, "paid": [120.0] * 10})
    low, high = settle.interval(days, rounds=200)
    assert low == pytest.approx(1.2) and high == pytest.approx(1.2)
