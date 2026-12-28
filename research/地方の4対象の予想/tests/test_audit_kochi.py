"""高知ファイナルの監査の部品（こわし方と、買い目の比べ方）の確かめ。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "analysis"
sys.path[:0] = [str(ROOT), str(ROOT / "kochi"), str(ROOT / "audit")]

import kochi_replay as replay  # noqa: E402


def test_区切りより前は変わらず_後はレースの中だけで1頭分ずつ入れ替わる() -> None:
    before = pd.DataFrame({"race_id": ["A"] * 6 + ["B"] * 6, "horse_no": [*range(1, 7)] * 2, "finish": [*range(1, 7)] * 2, "odds": np.arange(12.0)})
    after = replay.shuffled(before, ["finish", "odds"], (before["race_id"] == "B").to_numpy())
    pd.testing.assert_frame_equal(after[:6], before[:6])
    late, own = after[6:], before[6:]
    assert late["finish"].tolist() != own["finish"].tolist()
    assert sorted(zip(late["finish"], late["odds"])) == sorted(zip(own["finish"], own["odds"]))
    assert late["horse_no"].tolist() == own["horse_no"].tolist()


def bets(yen: int) -> pd.DataFrame:
    return pd.DataFrame([["A", "ワイド", 1, 2, 0, yen, "通常", "A"], ["A", "馬連", 1, 2, 0, 300, "通常", "A"]], columns=replay.BET)


def test_買い目の順番の違いは同じと見て_金額の違いと抜けは見つける() -> None:
    assert replay.different(bets(300)[::-1], bets(300)) == []
    assert replay.different(bets(200), bets(300)) == ["A"]
    assert replay.different(bets(300)[:0], bets(300)) == ["A"]
