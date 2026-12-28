"""4対象の合算のテスト（表は読まない）。"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "summary"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import base  # noqa: E402
import final_gate  # noqa: E402
import s01_combined as combined  # noqa: E402


def test_目標はちょうど100パーセントでは達成にしない() -> None:
    assert combined.goal(1.0).startswith("未達") and combined.goal(0.894).startswith("未達")
    assert combined.goal(1.001).startswith("最低") and combined.goal(1.21).startswith("優秀") and combined.goal(2.5).startswith("挑戦")


def test_合計は4対象がそろう期間だけで数える() -> None:
    assert combined.shared_span("選ぶ") == ("2025-07-01", "2026-04-01")
    assert combined.shared_span("最後") == ("2026-04-01", "2026-12-28")


def test_門が全部開くまで最後の期間は読まない(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(final_gate, "FOLDER", tmp_path)
    monkeypatch.setattr(final_gate, "_opened", set())
    (tmp_path / "開けた記録.csv").write_text(f"2026-12-28 20:00:00,{base.GRADED},abc,親\n", encoding="utf-8")
    with pytest.raises(PermissionError, match=base.SOUTH):
        combined.opened("最後")
    combined.opened("選ぶ")


def test_1レースの額をそろえても組どうしの比は変わらない() -> None:
    bets = pd.DataFrame({"race_id": ["a", "a", "b"], "stake": [300, 100, 500]})
    assert combined.same_race_yen(bets)["stake"].tolist() == [750, 250, 1000]
