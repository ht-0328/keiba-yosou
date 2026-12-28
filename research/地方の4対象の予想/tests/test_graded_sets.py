"""続きの研究の、1レース 1,000 円の組み合わせの検査。"""

from __future__ import annotations

import sys
from itertools import combinations, permutations
from pathlib import Path

import pandas as pd
import pytest

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "graded"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import c19_sets as sets  # noqa: E402


def race(wins: list[float], without: tuple[str, ...] = ()) -> sets.Race:
    share = [1 / win for win in wins]
    p = {number: value / sum(share) for number, value in enumerate(share, 1)}
    rows = [("単勝", number, 0, 0, p[number], wins[number - 1]) for number in p] + [("複勝", number, 0, 0, min(1.0, 3 * p[number]), 1.2) for number in p]
    rows += [(ticket, a, b, 0, 2 * p[a] * p[b], 5.0) for ticket in ("馬連", "ワイド") for a, b in combinations(p, 2)] + [("馬単", a, b, 0, p[a] * p[b], 9.0) for a, b in permutations(p, 2)]
    rows += [("3連複", *key, 6 * p[key[0]] * p[key[1]] * p[key[2]], 20.0) for key in combinations(p, 3)] + [("3連単", *key, p[key[0]] * p[key[1]] * p[key[2]], 90.0) for key in permutations(p, 3)]
    table = pd.DataFrame(rows, columns=["ticket", "a", "b", "c", "pm", "price"])
    table = table[~table["ticket"].isin(without)]
    return sets.Race(table.assign(ev_market=table["pm"] * table["price"]), 1)


FIRM, MIDDLE, CLOSE = [1.3, 5, 9, 15, 30, 60, 90, 99], [2.0, 4, 6, 9, 20, 40, 60, 90], [3.0, 3.5, 5, 6, 8, 12, 20, 30]


@pytest.mark.parametrize("name", list(sets.SETS))
@pytest.mark.parametrize("wins", [FIRM, MIDDLE, CLOSE])
@pytest.mark.parametrize("without", [(), ("馬単", "ワイド", "3連単")])
def test_いつも合計千円で_同じ組を2度買わない(name, wins, without):
    bets = sets.filled(race(wins, without), sets.SETS[name](race(wins, without)))
    assert sum(bet[4] for bet in bets) == sets.BUDGET and all(bet[4] % 100 == 0 for bet in bets)
    assert len({bet[:4] for bet in bets}) == len(bets) and not {bet[0] for bet in bets} & set(without)


def test_荒れやすいレースだけ_4番人気と5番人気の単勝を買う():
    pick = sets.SETS["イ 荒れやすいレースは4〜5番人気の単勝"]
    assert pick(race(CLOSE)) == [("単勝", 4, 0, 0, 500), ("単勝", 5, 0, 0, 500)]
    assert pick(race(FIRM)) == []
