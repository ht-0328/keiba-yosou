"""組の確率（馬単・馬連・ワイド・3連複・3連単・複勝圏）の作り方を、架空の値で確かめる。"""

from __future__ import annotations

import numpy as np
import pytest

from 地方の予想の作り直し.analysis import combo

P = np.array([0.4, 0.3, 0.2, 0.1])


def test_馬単と3連単の確率は_全部の並びで1になる():
    exacta, trifecta = combo.order_probabilities(P, 0.8, 0.6)
    assert exacta.sum() == pytest.approx(1.0)
    assert trifecta.sum() == pytest.approx(1.0)
    assert np.diag(exacta).sum() == 0.0
    assert trifecta[0, 0, 1] == 0.0 and trifecta[0, 1, 0] == 0.0 and trifecta[1, 0, 0] == 0.0


def test_λが1なら_素直な割り振りの式のとおり():
    exacta, trifecta = combo.order_probabilities(P, 1.0, 1.0)
    assert exacta[0, 1] == pytest.approx(0.4 * 0.3 / 0.6)
    assert trifecta[0, 1, 2] == pytest.approx(0.4 * (0.3 / 0.6) * (0.2 / 0.3))


def test_λが小さいほど_人気薄が2着に来やすくなる():
    plain, _ = combo.order_probabilities(P, 1.0, 1.0)
    flat, _ = combo.order_probabilities(P, 0.5, 0.5)
    assert flat[0, 3] > plain[0, 3]
    assert flat.sum(axis=1) == pytest.approx(P)          # 1着の確率は変わらない


def test_順不同の券種は並びを足したもの():
    exacta, trifecta = combo.order_probabilities(P, 0.8, 0.6)
    quinella = combo.quinella(exacta)
    trio = combo.trio(trifecta)
    assert quinella[0, 1] == pytest.approx(exacta[0, 1] + exacta[1, 0])
    assert np.triu(quinella, 1).sum() == pytest.approx(1.0)
    assert trio[0, 1, 2] == pytest.approx(trio[2, 0, 1])
    assert sum(trio[i, j, k] for i in range(4) for j in range(i + 1, 4) for k in range(j + 1, 4)) == pytest.approx(1.0)


def test_ワイドは3組が的中するので_全部の組で3になる():
    _, trifecta = combo.order_probabilities(P, 0.8, 0.6)
    wide = combo.wide(combo.trio(trifecta))
    assert np.triu(wide, 1).sum() == pytest.approx(3.0)


def test_複勝圏の確率は_3着以内は合計3_2着以内は合計2():
    exacta, trifecta = combo.order_probabilities(P, 0.8, 0.6)
    assert combo.place(trifecta).sum() == pytest.approx(3.0)
    assert combo.top2(exacta).sum() == pytest.approx(2.0)
    assert (np.diff(combo.place(trifecta)) < 0).all()      # 強い馬ほど高い


def test_3頭のレースは_3連単の全部の並びがそろう():
    _, trifecta = combo.order_probabilities(np.array([0.5, 0.3, 0.2]), 1.0, 1.0)
    assert trifecta.sum() == pytest.approx(1.0)
    assert (trifecta > 0).sum() == 6


def test_着順ごとの確率から作った表は_1着と2着と3着の合計が元の確率に合う():
    win = np.array([0.50, 0.25, 0.15, 0.07, 0.03])
    second = np.array([0.20, 0.35, 0.25, 0.12, 0.08])          # 2番手の馬は、勝つより2着が多い
    third = np.array([0.12, 0.20, 0.33, 0.20, 0.15])
    exacta, trifecta = combo.position_tables(win, second, third)
    assert np.allclose(np.diag(exacta), 0.0)
    assert np.allclose(exacta.sum(axis=1), win, atol=1e-6)
    assert np.allclose(exacta.sum(axis=0), second, atol=1e-4)
    assert np.allclose(trifecta.sum(axis=2), exacta, atol=1e-6)
    assert np.allclose(trifecta.sum(axis=(0, 1)), third, atol=1e-4)
    assert trifecta[0, 0, 1] == 0.0 and trifecta[0, 1, 0] == 0.0 and trifecta[1, 0, 0] == 0.0


def test_2頭のレースでも_馬単の表は作れる():
    exacta, trifecta = combo.position_tables(np.array([0.7, 0.3]), np.array([0.3, 0.7]), np.array([0.5, 0.5]))
    assert np.allclose(exacta, [[0.0, 0.7], [0.3, 0.0]])
    assert trifecta.sum() == 0.0
