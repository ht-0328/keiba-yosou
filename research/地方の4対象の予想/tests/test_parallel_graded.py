"""並行記録の交流重賞の段（同じ名前の部品が混ざらないように、ファイルを分ける）。"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "parallel"):
    sys.path.insert(0, str(folder))

import decide_graded  # noqa: E402


def test_買い目を作れないレースは_理由を残して続ける(monkeypatch):
    def refuse(card):
        raise decide_graded.strategy.NoTicket("出走馬の表が無い")

    monkeypatch.setattr(decide_graded.strategy, "decide", refuse)
    assert decide_graded.decided(14, {"r1": object()}) == ([], {"r1": "出走馬の表が無い"})


def test_検査に通らない判断は_止める(monkeypatch):
    card = decide_graded.Card("r1", pd.DataFrame({"horse_no": [1, 2], "frame": [1, 2], "win": [2.0, 3.0]}), ("複勝",), {}, True)
    bad = decide_graded.decision.Decision("r1", decide_graded.base.GRADED, {1: "◎"}, [("複勝", 2, 0, 0, 100)])
    monkeypatch.setattr(decide_graded.strategy, "decide", lambda card: bad)
    with pytest.raises(ValueError, match="r1"):
        decide_graded.decided(14, {"r1": card})
