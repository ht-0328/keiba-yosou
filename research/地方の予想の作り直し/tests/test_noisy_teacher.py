"""学ぶときの市場に誤差を入れる部品を、架空の値で確かめる。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from 地方の予想の作り直し.analysis import a41_noisy_teacher as noisy


def pool(lose: float, win: float) -> dict[tuple[int, int], np.ndarray]:
    return {(level, flag): np.full(50, win if flag else lose) for level in range(len(noisy.ODDS_EDGES) + 1) for flag in (0, 1)}


def race() -> pd.DataFrame:
    return pd.DataFrame({"race_id": ["a", "a"], "win_odds": [2.0, 2.0], "won": [1, 0], "m_prob": [0.5, 0.5], "m_log_prob": np.log([0.5, 0.5]), "m_rank": [1.0, 2.0], "m_top1": 0.5, "m_entropy": 0.0})


def test_外れが無ければ_確定の市場のまま():
    out = noisy.noisy_market(race(), pool(0.0, 0.0), np.random.default_rng(1))
    assert out["m_prob"].tolist() == pytest.approx([0.5, 0.5])


def test_勝つ馬の見立ては_確定より高いオッズに外れる():
    out = noisy.noisy_market(race(), pool(0.0, np.log(0.5)), np.random.default_rng(1))          # 勝つ馬は見立ての半分のオッズまで売れた
    assert out["m_prob"].tolist() == pytest.approx([1 / 3, 2 / 3])          # 見立てでは 4 倍と 2 倍
    assert out["m_rank"].tolist() == [2.0, 1.0]
    assert out["m_log_prob"].tolist() == pytest.approx(np.log([1 / 3, 2 / 3]))


def test_元の表は書き換えない():
    table = race()
    noisy.noisy_market(table, pool(0.3, -0.3), np.random.default_rng(1))
    assert table["m_prob"].tolist() == [0.5, 0.5]
