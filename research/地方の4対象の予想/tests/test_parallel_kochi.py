"""並行記録の高知ファイナルの段（同じ名前の部品が混ざらないように、ファイルを分ける）。"""

from __future__ import annotations

import sys
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "parallel"):
    sys.path.insert(0, str(folder))

import decide_kochi  # noqa: E402


def test_売れ方の指数の無い年は_決めた方式の最後の年の値を使う():
    powers = {2025: {"単勝": 1}, 2026: {"単勝": 2}}
    assert decide_kochi.with_later_years(powers, "2026-12-31") == powers
    assert decide_kochi.with_later_years(powers, "2027-01-05")[2027] == {"単勝": 2}
