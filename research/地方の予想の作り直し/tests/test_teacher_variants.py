"""上限の予想の作り方の比べ（形の平均・ずれの倍率・学ぶ側の形の指定）を、架空の値で確かめる。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from 地方の予想の作り直し.analysis import a32_transfer as transfer
from 地方の予想の作り直し.analysis import a36_teacher_variants as variants


def race() -> pd.DataFrame:
    """2頭のレース1つ。市場は五分五分で、形 x は1頭目を高く、形 y は同じに見ている。"""
    return pd.DataFrame({"race_id": ["a", "a"], "m_log_prob": np.log([0.5, 0.5]), "x": [np.log(3.0), 0.0], "y": [0.0, 0.0]})


def test_ずれが無ければ_市場の確率のまま():
    assert variants.probability(race(), ("y",), 1.0).tolist() == pytest.approx([0.5, 0.5])


def test_ずれを足すと_その馬の確率が上がる():
    assert variants.probability(race(), ("x",), 1.0).tolist() == pytest.approx([0.75, 0.25])


def test_形の平均と倍率は_ずれを小さくする():
    half = variants.probability(race(), ("x",), 0.5)
    mean = variants.probability(race(), ("x", "y"), 1.0)
    assert half.tolist() == pytest.approx(mean.tolist())
    assert 0.5 < half[0] < 0.75
    assert variants.probability(race(), ("x",), 0.0).tolist() == pytest.approx([0.5, 0.5])


def test_成績は_期待値の高い順に決めた割合のレースで数える():
    count = 60
    part = pd.DataFrame({"race_id": np.repeat(np.arange(count), 2), "won": [1, 0] * count, "win_odds": [2.0, 2.0] * count, "win_payout": [200.0, np.nan] * count})
    p = np.tile([0.6, 0.4], count)          # どのレースも1頭目が期待値 1.2 で勝つ
    cells = variants.measure(part, p)
    assert cells[0] == f"{np.log(0.6):.4f}"
    assert cells[1] == "1.20"          # 10% の線
    assert cells[2:4] == ["100.0%", "200.0%"]


def test_学ぶ側の形は_指定が無ければ今までと同じ(monkeypatch):
    monkeypatch.delenv("LOCAL_REBUILD_SHAPE", raising=False)
    assert transfer.shape() == {"names": ["s1"], "shrink": 1.0, "tag": ""}
    assert transfer.file_tag(False) == ""
    assert transfer.file_tag(True, "最後") == "-q-final"


def test_学ぶ側の形を選ぶと_ファイル名に印が付く(monkeypatch):
    monkeypatch.setenv("LOCAL_REBUILD_SHAPE", "b5")
    assert len(transfer.shape()["names"]) == 5
    assert set(transfer.shape()["names"]) <= set(variants.SHAPES)
    assert transfer.file_tag(True) == "-b5-q"
