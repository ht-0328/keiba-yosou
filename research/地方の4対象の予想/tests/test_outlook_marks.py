"""見立ての印（notice/outlook_marks.py）のテスト。馬と数字は架空。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "notice"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import base  # noqa: E402
import decision  # noqa: E402
import outlook_marks  # noqa: E402

#: 勝つ確率は 1番がいちばん高く、8番がいちばん低い。人気も同じ順。
CHANCES = (0.30, 0.20, 0.15, 0.12, 0.09, 0.07, 0.05, 0.02)


def horses(chances: tuple[float, ...] = CHANCES, frames: tuple[int, ...] | None = None) -> pd.DataFrame:
    size = len(chances)
    return pd.DataFrame({"horse_no": range(1, size + 1), "frame": frames or tuple(range(1, size + 1)), "rank": np.arange(1, size + 1, dtype=float), "p_win": chances})


def made(marks: dict[int, str], bets: list, target: str = base.BANEI) -> decision.Decision:
    return decision.Decision("2026010183190101", target, marks, bets, decision.NORMAL, "B", ["理由"])


def test_上の5頭は勝つ確率の順_1番人気も外さない() -> None:
    found = outlook_marks.shown(made({4: "◎", 1: "○", 2: "▲"}, [("単勝", 4, 0, 0, 100)]), horses())
    assert found == {1: "◎", 2: "○", 3: "▲", 4: "△", 5: "△"}          # 買う馬（4番）は上の5頭にいるので、勝つ確率の印


def test_買う馬が上の5頭にいなければ_その馬は星() -> None:
    found = outlook_marks.shown(made({7: "◎", 1: "○", 2: "▲", 8: "☆"}, [("単勝", 7, 0, 0, 100)]), horses())
    assert found == {1: "◎", 2: "○", 3: "▲", 4: "△", 5: "△", 7: "☆", 8: "☆"}


def test_買い目に入る馬には_必ず印がある() -> None:
    bets = [("3連単", 6, 1, 7, 100), ("3連単", 6, 7, 1, 100)]
    found = outlook_marks.shown(made({6: "◎", 1: "○", 7: "△", 8: "△"}, bets, base.KOCHI_FINAL), horses())
    assert found[6] == "☆" and found[7] == "注" and 8 not in found          # 8番は買い目に無いので、印が無くなる


def test_消は_上の5頭にいなければ消のまま_いれば勝つ確率の印() -> None:
    found = outlook_marks.shown(made({3: "◎", 2: "消", 6: "消", 7: "注"}, [("単勝", 3, 0, 0, 100)]), horses())
    assert found[2] == "○" and found[6] == "消" and found[7] == "注" and found[3] == "▲"


def test_枠の券種は_買う枠の印の馬に印が残る() -> None:
    frames = (1, 2, 3, 4, 5, 6, 7, 7)
    found = outlook_marks.shown(made({7: "◎", 1: "○", 8: "消"}, [("枠連", 1, 7, 0, 100)], base.SOUTH), horses(frames=frames))
    assert found[7] == "☆" and found[8] == "消" and found[1] == "◎"


def test_同じ確率なら人気の上の馬_次に馬番の小さい馬() -> None:
    table = horses((0.2, 0.2, 0.2, 0.2, 0.2)).assign(rank=[3.0, 1.0, 2.0, np.nan, np.nan])
    assert outlook_marks.order(table) == [2, 3, 1, 4, 5]


def test_勝つ確率が無ければ_決めた方式の印のまま() -> None:
    marks = {4: "◎", 1: "○"}
    table = horses().assign(p_win=np.nan)
    assert outlook_marks.shown(made(marks, [("単勝", 4, 0, 0, 100)]), table) == marks
