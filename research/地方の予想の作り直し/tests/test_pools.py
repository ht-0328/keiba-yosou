"""券種ごとのオッズから勝つ確率を読む部品を、強さの分かっている架空のレースで確かめる。"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from 地方の予想の作り直し.analysis import pools

TRUE = np.array([[0.40, 0.25, 0.15, 0.10, 0.06, 0.04], [0.30, 0.28, 0.20, 0.12, 0.10, 0.0]])          # 2つ目は5頭立て
START = np.array([[0.30, 0.20, 0.20, 0.10, 0.10, 0.10], [0.20, 0.20, 0.20, 0.20, 0.20, 0.0]])
FRAMES = np.array([[1, 2, 3, 4, 5, 5], [1, 2, 3, 4, 5, 0]])


def to_odds(probability: np.ndarray) -> np.ndarray:
    """控除率 25% のオッズ（確率 0 の組は発売なし）。"""
    with np.errstate(divide="ignore"):
        return np.where(probability > 0, 0.75 / np.where(probability > 0, probability, 1.0), np.nan)


def test_3着までの組の確率は_全部足すと1():
    three = pools.trifecta(TRUE)
    assert three.sum(axis=(1, 2, 3)) == pytest.approx([1.0, 1.0])
    # 式どおりか、1組を手で確かめる
    assert three[0, 0, 1, 2] == pytest.approx(0.40 * 0.25 / 0.60 * 0.15 / 0.35)
    for a, b in itertools.product(range(6), repeat=2):
        assert three[0, a, a, b] == three[0, a, b, a] == three[0, b, a, a] == 0


def test_馬連_ワイドのオッズから_元の強さを読み戻せる():
    for probability in (pools.quinella, pools.wide):
        found = pools.strength_from_pairs(to_odds(probability(TRUE)), START, probability, rounds=400)
        assert found == pytest.approx(TRUE, abs=0.003)


def test_複勝のオッズから_元の強さを読み戻せる():
    paid = np.array([3, 2])
    found = pools.strength_from_place(to_odds(pools.place(TRUE, paid)), START, paid, rounds=400)
    assert found == pytest.approx(TRUE, abs=0.005)


def test_枠連のオッズから_枠の強さを読み戻し_同じ枠の中の比は単勝のまま():
    found = pools.strength_from_brackets(to_odds(pools.bracket_pairs(TRUE, FRAMES)), START, FRAMES, rounds=400)
    assert found[0, :4] == pytest.approx(TRUE[0, :4], abs=0.01)
    assert found[0, 4] + found[0, 5] == pytest.approx(0.10, abs=0.01)
    assert found[0, 4] / found[0, 5] == pytest.approx(1.0)          # 始めの強さが同じだったので同じまま
    assert found[1] == pytest.approx(TRUE[1], abs=0.01)


def test_馬単_3連単の1着の割合は勝つ確率():
    assert pools.first_share(to_odds(pools.exacta(TRUE))) == pytest.approx(TRUE)
    assert pools.first_share(to_odds(pools.trifecta(TRUE))) == pytest.approx(TRUE)


def test_3連複のオッズから_元の強さを読み戻せる():
    assert pools.trio(TRUE).sum(axis=(1, 2, 3)) == pytest.approx([1.0, 1.0])
    assert pools.strength_from_trio(to_odds(pools.trio(TRUE)), START, rounds=400) == pytest.approx(TRUE, abs=0.005)
