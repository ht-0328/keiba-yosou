"""9券種の確率（tickets）と精算（money）・対象の見分け（targets）を、手で数えられる小さい例で確かめる。"""

from __future__ import annotations

import sys
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))

import base  # noqa: E402
import money  # noqa: E402
import targets  # noqa: E402
import tickets  # noqa: E402

NUMBERS, FRAMES = [1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 5, 6, 7, 8, 8]
RACE = "2026010144010101"


def brute(order: np.ndarray, frames: list[int]) -> dict[tuple, float]:
    """全部の着順を1つずつ見て、当たる組に足す（tickets と別のやり方の答え）。"""
    out: dict[tuple, float] = {}
    for i, j, k in permutations(range(len(NUMBERS)), 3):
        p, (x, y, z), (f, g) = order[i, j, k], (NUMBERS[i], NUMBERS[j], NUMBERS[k]), (frames[i], frames[j])
        hits = [("単勝", x, 0, 0), *[("複勝", n, 0, 0) for n in (x, y, z)], ("馬単", x, y, 0), ("馬連", *sorted((x, y)), 0), ("3連単", x, y, z), ("3連複", *sorted((x, y, z))),
                *[("ワイド", *sorted(pair), 0) for pair in ((x, y), (x, z), (y, z))], ("枠単", f, g, 0), ("枠連", *sorted((f, g)), 0)]
        for hit in hits:
            out[hit] = out.get(hit, 0.0) + p
    return out


@pytest.mark.parametrize("frames", [FRAMES, [1, 1, 1, 2, 3, 3, 5, 8, 8]])
def test_9券種の確率は_全部の着順を1つずつ数えた答えと同じ(frames):
    order = tickets.order_table(np.random.default_rng(3).random(9), 0.9, 0.8)
    table = tickets.probabilities(order, NUMBERS, frames)
    found = {(row.ticket, row.a, row.b, row.c): row.p for row in table.itertuples()}
    want = brute(order, frames)
    assert set(found) == set(want)
    assert all(found[key] == pytest.approx(want[key]) for key in want)
    total = table.groupby("ticket")["p"].sum()
    assert total["複勝"] == pytest.approx(3) and total["ワイド"] == pytest.approx(3) and total["枠単"] == pytest.approx(1) and total["枠連"] == pytest.approx(1)


def test_少頭数の複勝は2着まで_発売の無い券種は出さない():
    order = tickets.order_table([0.3, 0.2, 0.2, 0.2, 0.1])
    table = tickets.probabilities(order, [1, 2, 3, 4, 5], [1, 2, 3, 4, 5], sold=("単勝", "複勝"))
    assert set(table["ticket"]) == {"単勝", "複勝"}
    assert table.loc[table["ticket"] == "複勝", "p"].sum() == pytest.approx(2)


def book() -> money.Book:
    payouts = pd.DataFrame([(RACE, "馬連", 2, 9, 0, 1500), (RACE, "枠連", 8, 8, 0, 900), (RACE, "枠単", 0, 0, 0, 70), (RACE, "単勝", 9, 0, 0, 300), (RACE, "単勝", 2, 0, 0, 200)], columns=[*money.KEYS, "payout"])
    refunds = pd.DataFrame([(RACE, 5, "馬"), (RACE, 5, "枠"), (RACE, 7, "同枠")], columns=["race_id", "number", "kind"])
    sold = pd.DataFrame([(RACE, ticket, int(ticket != "ワイド"), 1000) for ticket in base.TICKETS], columns=["race_id", "ticket", "sold", "votes"])
    return money.Book(payouts, refunds, sold)


def bets(*rows: tuple) -> pd.DataFrame:
    return pd.DataFrame([(RACE, ticket, a, b, 0, 100) for ticket, a, b in rows], columns=[*money.KEYS, "stake"])


def test_精算は_順番の無い組をそろえ_同着も特払も払う():
    done = money.settle(bets(("馬連", 9, 2), ("枠連", 8, 8), ("枠単", 1, 2), ("単勝", 9, 0), ("単勝", 2, 0), ("単勝", 3, 0)), book())
    assert done["paid"].tolist() == [1500, 900, 70, 300, 200, 0]


def test_返還は_馬番と枠番を取り違えない():
    done = money.settle(bets(("馬連", 5, 9), ("枠連", 5, 8), ("枠連", 7, 7), ("枠連", 7, 8), ("馬連", 7, 8)), book())
    assert done["refunded"].tolist() == [True, True, True, False, False]
    assert done["stake"].sum() == 200 and done["refunded_stake"].sum() == 300


def test_枠の返還の印が欠けていても_返還の馬から補う():
    entries = pd.DataFrame([(RACE, 1, 1, "0"), (RACE, 2, 1, "1"), (RACE, 3, 2, "1"), (RACE, 4, 3, "1"), (RACE, 5, 3, "0"), (RACE, 6, 3, "0")], columns=["race_id", "horse_no", "frame", "abnormal"])
    refunds = pd.DataFrame([(RACE, number, "馬") for number in (2, 3, 4)], columns=["race_id", "number", "kind"])
    found = money.with_frames(refunds, entries)
    assert set(found.loc[found["kind"] != "馬", ["number", "kind"]].itertuples(index=False, name=None)) == {(1, "同枠"), (2, "枠")}


def test_払戻も確定オッズも無い枠の券種は_発売なしに直す():
    sold = pd.DataFrame([(RACE, "枠連", 1), (RACE, "枠単", 1), (RACE, "馬連", 1)], columns=["race_id", "ticket", "sold"])
    payouts = pd.DataFrame([(RACE, "馬連"), (RACE, "枠単")], columns=["race_id", "ticket"])
    assert money.really_sold(sold, payouts, {"枠連": set(), "枠単": set()})["sold"].tolist() == [0, 1, 1]


def test_発売の無い券種を買おうとしたら止める():
    with pytest.raises(ValueError, match="発売の無い"):
        money.settle(bets(("ワイド", 1, 2)), book())


def races_of(*rows: tuple) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["venue", "grade", "name", "subtitle", "jra_horses"])


def test_対象は競走の区分で決める_南関東の交流重賞は二重に入らない():
    races = races_of(("44", "A", "帝王賞", "", 6), ("44", "Q", "黒潮盃", "", 0), ("50", "C", "兵庫ジュニアグランプリ", "", 5), ("54", "", "２０２２ファイナルレース", "", 0), ("54", "", "黒潮特別", "ファイナルレース", 0),
                     ("54", "", "最終競走", "", 0), ("83", "P", "ばんえい記念", "", 0), ("55", "S", "九州の重賞", "", 0))
    assert targets.classify(races).tolist() == [base.GRADED, base.SOUTH, base.GRADED, base.KOCHI_FINAL, base.KOCHI_FINAL, base.OTHER, base.BANEI, base.OTHER]


def test_格の無い重賞は_中央の馬が出馬表にいれば交流重賞に入る():
    races = races_of(("55", "S", "霧島賞", "", 4), ("55", "P", "たんぽぽ賞", "", 6), ("45", "S", "神奈川記念", "", 6), ("83", "P", "ばんえいの重賞", "", 1))
    assert targets.classify(races).tolist() == [base.GRADED, base.GRADED, base.GRADED, base.BANEI]
    assert targets.ungraded_exchange(races).tolist() == [True, True, True, False]


def test_準重賞と特別と条件交流は_中央の馬が出ても交流重賞に入らない():
    races = races_of(("44", "T", "準重賞", "", 7), ("45", "E", "条件交流の特別", "", 7), ("55", "E", "九州産の特別", "", 5), ("47", "", "条件交流", "", 6))
    assert targets.classify(races).tolist() == [base.SOUTH, base.SOUTH, base.OTHER, base.OTHER]


def test_ダートグレードは_中央の馬が1頭もいなくても交流重賞のまま():
    races = races_of(("35", "C", "クラスターカップ", "", 0))
    assert targets.classify(races).tolist() == [base.GRADED] and not targets.ungraded_exchange(races).any()
