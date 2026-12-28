"""南関東の監査の部品（買い目の比べ方・当たりを引く世界・こわし方）の確かめ。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "analysis"
sys.path[:0] = [str(ROOT), str(ROOT / "south"), str(ROOT / "audit")]

import s04_break_day as breaking  # noqa: E402
import s08_best_of_many as many  # noqa: E402
import south_replay as replay  # noqa: E402


def bets(a: int) -> pd.DataFrame:
    return pd.DataFrame([["20250701440001", "単勝", a, 0], ["20250701440001", "枠連", 1, 2], ["20250901440001", "単勝", 9, 0]], columns=replay.KEYS)


def test_買い目の違いを見つけ_順番の違いは同じと見る() -> None:
    assert replay.differ(bets(3)[::-1], bets(3)) == []
    assert replay.differ(bets(4), bets(3)) == ["20250701440001"]
    assert replay.differ(bets(3)[:2], bets(3)) == ["20250901440001"]
    assert replay.differ(bets(3)[:2], bets(3), before="20250801") == []


def test_世界ごとに_どのレースも当たりは1つで_確率のとおりに当たる() -> None:
    table = pd.DataFrame({"race_id": ["A"] * 2 + ["B"] * 3, "q": [0.8, 0.2, 0.1, 0.3, 0.6], "final": [1.0, 4.0, 8.0, 3.0, 1.5]})
    out = many.draw(table, "q", 4000, np.random.default_rng(1))
    hit = out > 0
    assert (hit[:, :2].sum(axis=1) == 1).all() and (hit[:, 2:].sum(axis=1) == 1).all()
    np.testing.assert_allclose(hit.mean(axis=0), table["q"], atol=0.03)
    assert set(np.unique(out[:, 1])) == {0.0, 4.0}


def test_払戻のこわし方は_区切りより前を変えない() -> None:
    table = pd.DataFrame({"race_id": ["202506304401", "202507014401"], "a": [1, 2], "b": [3, 4], "c": [0, 0], "payout": [5.0, 6.0]}).astype({"a": "int32", "b": "int32"})
    made = breaking.spoiled_payouts(lambda: table, "2025-07-01")()
    pd.testing.assert_frame_equal(made.iloc[:1], table.iloc[:1])
    assert made.iloc[1]["payout"] != 6.0 and made.iloc[1]["a"] <= made.iloc[1]["b"]
