"""ばんえいの監査の部品（着順から当たりの組を作るところ）の確かめ。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "analysis"
sys.path[:0] = [str(ROOT), str(ROOT / "audit")]

import winning  # noqa: E402

FINISH = np.array([[7, 2, 5]])


def test_当たりの組は_順番の無い券種では小さい順() -> None:
    found = {ticket: sorted(int(one[0]) for one in winning.winners(FINISH, ticket, 9)) for ticket in ("単勝", "複勝", "馬連", "馬単", "ワイド", "3連複", "3連単")}
    assert found == {"単勝": [70000], "複勝": [20000, 50000, 70000], "馬連": [20700], "馬単": [70200], "ワイド": [20500, 20700, 50700], "3連複": [20507], "3連単": [70205]}


def test_7頭までの複勝は2着まで() -> None:
    assert len(winning.winners(FINISH, "複勝", 7)) == 2
