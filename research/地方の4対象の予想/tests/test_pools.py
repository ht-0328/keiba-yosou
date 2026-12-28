"""券種の部品（着順の確率・確定の払戻の見込み・市場の見立て）を、手で確かめられる例で確かめる。学んだ係数のファイルは使わない。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis" / "pools"))

import pool_paths  # noqa: E402,F401
import base  # noqa: E402
import c02_payout_fit as fit  # noqa: E402
import pool_features as features  # noqa: E402
import pool_order  # noqa: E402
import pool_payout  # noqa: E402
import pools  # noqa: E402
import tickets  # noqa: E402

PLAIN = {"first": 1.0, "second": 0.8, "third": 0.7, "near_second": [0.0] * 3, "near_third": [0.0] * 3}
LANES = {**PLAIN, "near_second": [0.4, 0.2, 0.1], "near_third": [0.2, 0.1, 0.0]}
NUMBERS, FRAMES = [1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 5, 6, 7, 8, 8]
WIN = np.array([0.25, 0.2, 0.15, 0.1, 0.1, 0.08, 0.06, 0.04, 0.02])


def test_上乗せが無ければ_共通部品の着順の表と同じ():
    assert np.allclose(pool_order.order(WIN, NUMBERS, "", PLAIN), tickets.order_table(WIN, 0.8, 0.7))


def test_馬番の近さを入れても_勝つ確率は変わらず_隣どうしの馬連だけ増える():
    plain, lanes = (pool_order.order(WIN, NUMBERS, "", power) for power in (PLAIN, LANES))
    assert np.allclose(lanes.sum(axis=(1, 2)), WIN) and lanes.sum() == pytest.approx(1)
    index = np.arange(9)
    assert not lanes[index, index].any() and not lanes[index, :, index].any() and not lanes[:, index, index].any()
    before, after = (table.sum(axis=2) + table.sum(axis=2).T for table in (plain, lanes))
    assert after[0, 1] > before[0, 1] and after[0, 8] < before[0, 8]


def test_欠けた馬番があっても_馬番の差で数える():
    order = pool_order.order([0.5, 0.3, 0.2], [2, 3, 9], "", LANES)
    assert order[0, 1].sum() / 0.5 == pytest.approx(0.3 ** 0.8 * np.exp(0.4) / (0.3 ** 0.8 * np.exp(0.4) + 0.2 ** 0.8))


def test_複勝の割合の速い計算は_前の研究の計算と同じ():
    strength = np.random.default_rng(1).dirichlet(np.ones(features.HORSES), 3)
    for paid in (2, 3):
        assert np.allclose(features.place_share(strength, np.full(3, paid)), pools.place(strength, np.full(3, paid)))


def board() -> features.Board:
    win = np.full((1, features.HORSES), np.nan)
    win[0, :9] = 0.788 / WIN
    frames = np.zeros((1, features.HORSES), dtype=int)
    frames[0, :9] = FRAMES
    empty = np.full_like(win, np.nan)
    return features.board(win, empty, empty, np.full((1, 8, 8), np.nan), None, frames)


@pytest.mark.parametrize("ticket", base.TICKETS)
def test_券種の割合は_9券種の確率の部品と同じ組と値になる(ticket):
    a, b, c = pool_payout.combinations(ticket, np.array(NUMBERS), np.array(FRAMES))
    want = tickets.probabilities(pool_order.order(WIN, NUMBERS, "", LANES), NUMBERS, FRAMES, (ticket,)).set_index(["a", "b", "c"])["p"]
    assert len(want) == len(a)
    use = board()
    got = features.market(ticket, use.strengths["単勝"], use.frames, use.paid, LANES, lanes=True)
    place = tuple(np.asarray(one) - 1 for one in (a, b, c)[:base.SIZE[ticket]])
    assert np.allclose(got[(0, *place)], want.loc[list(zip(a, b, c))].to_numpy())


def test_材料の列は_名前の数と同じで_ほかの券種が無ければ差は0():
    for ticket in base.TICKETS:
        a, b, c = pool_payout.combinations(ticket, np.array(NUMBERS), np.array(FRAMES))
        x = features.rows(ticket, board(), LANES, np.zeros(len(a), dtype=int), a, b, c)
        assert x.shape == (len(a), len(features.names(ticket))) and np.isfinite(x).all()
        assert not x[:, 1:4].any()


def test_係数は_その日より前の四半期のものを使い_最後の期間は止める():
    assert pool_payout.quarter("2025-08-15") == "2025-07-01"
    assert pool_payout.quarter("2026-12-01") == base.FINAL_FROM


def test_割合の当てはめは_答えと同じ割合を取り戻す():
    rng = np.random.default_rng(0)
    race = np.repeat(np.arange(400), 8)
    x = rng.normal(size=(3200, 2))
    share = pool_payout.score(x, np.array([1.3, -0.5]), race, 400)
    beta = fit.fit_share(x, race, share, np.ones(400))
    assert beta == pytest.approx([1.3, -0.5], abs=0.01)


def test_当たりの直しは_平均の比を取り戻す():
    rng = np.random.default_rng(0)
    columns = np.column_stack([np.ones(5000), rng.normal(size=5000)])
    ratio = np.exp(-0.2 + 0.1 * columns[:, 1]) * rng.gamma(20, 1 / 20, 5000)
    assert fit.fit_hit(columns, ratio, np.ones(5000)) == pytest.approx([-0.2, 0.1], abs=0.02)


def test_1レースの見込みは_売られている券種だけを返す(monkeypatch):
    fitted = {ticket: {"weights": [1.0] + [0.0] * (len(features.names(ticket)) - 1), "rate": [0.75, 0.75], "hit": [0.0] * 6} for ticket in base.TICKETS}
    monkeypatch.setattr(pool_payout, "model_for", lambda *_: fitted)
    monkeypatch.setattr(pool_order, "powers", lambda: {base.SOUTH: PLAIN})
    horses = pd.DataFrame({"horse_no": [*NUMBERS, 10], "win": [*(0.788 / WIN), np.nan], "place_low": 1.5, "place_high": 2.0})
    table = pool_payout.expected_payout(horses, None, {**dict(zip(NUMBERS, FRAMES)), 10: 8}, base.SOUTH, 10, "2025-08-01", sold=("単勝", "馬連", "枠連"))
    assert set(table["ticket"]) == {"単勝", "馬連", "枠連"} and 10 not in set(table.loc[table["ticket"] == "馬連", "b"])
    win = table[table["ticket"] == "単勝"].set_index("a")["odds_hat"]
    assert win[1] == pytest.approx(0.75 / WIN[0])


def test_枠の買い方は_線を超えた組を_期待値の高い順に上限まで選ぶ():
    import c15_frame_bets as frames
    table = pd.DataFrame({"race_id": ["R1"] * 4 + ["R2"], "ticket": ["枠連", "枠連", "枠単", "枠連", "枠連"], "a": [1, 2, 3, 4, 5], "b": [2, 3, 4, 5, 6], "value": [1.3, 1.5, 2.0, 1.1, 1.0]})
    one = frames.choose(table, "枠連", 1.2, 5)
    assert one[["race_id", "a", "stake"]].to_numpy().tolist() == [["R1", 2, 100], ["R1", 1, 100]]
    both = frames.choose(table, "枠連＋枠単", 1.0, 2)
    assert both["value"].tolist() == [2.0, 1.5, 1.0]


def test_枠の買い方の形は_作るの成績だけで決める():
    import c15_frame_bets as frames
    row = {"線": 1.0, "点数の上限": 1, "購入率": 0.5}
    rows = pd.DataFrame([{**row, "券種の形": "枠連", "期間": "作る", "払戻の上位5件を除いた回収率": 0.9}, {**row, "券種の形": "枠単", "期間": "選ぶ", "払戻の上位5件を除いた回収率": 2.0},
                         {**row, "券種の形": "枠連＋枠単", "期間": "作る", "払戻の上位5件を除いた回収率": 1.5, "購入率": 0.05}])
    assert frames.chosen_form(rows) == ("枠連", 1.0, 1)
