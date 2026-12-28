"""ばんえいの本番の部品（analysis/live/live_banei.py）の、差し替えの部品を確かめる（合成データだけ）。"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "live"):
    sys.path.insert(0, str(folder))

import live_banei  # noqa: E402
from live_race import LiveRace  # noqa: E402

RACE, EARLIER, LATER = "2026122983190505", "2026122983190504", "2026122983190506"


def test_1段目の予想は_このレースの分を足し_材料の無いレースを除く() -> None:
    saved = pd.DataFrame({"race_id": [EARLIER, RACE, LATER], "horse_no": [1, 1, 1], "a1": [0.1, 0.2, 0.3]})
    mine = pd.DataFrame({"race_id": [RACE, RACE], "horse_no": [1, 2], "a1": [0.5, 0.6]})
    reader = live_banei.ScoresWithRace(lambda seeds, period: saved, mine, known={EARLIER, RACE})
    table = reader([1, 2], "最後")
    assert list(zip(table["race_id"], table["a1"])) == [(EARLIER, 0.1), (RACE, 0.5), (RACE, 0.6)]          # 古い行と、あとのレースの行は入らない


def test_発売の有無が読めなければ_ふだん売っている券種() -> None:
    sold = pd.DataFrame({"race_id": [RACE, RACE, RACE], "ticket": ["単勝", "馬連", "枠単"], "sold": [1, 1, 0]})
    live_banei.NOTES.clear()
    assert live_banei.tickets_on_sale(RACE, SimpleNamespace(sold=sold)) == ["単勝", "馬連"]
    assert live_banei.tickets_on_sale(LATER, SimpleNamespace(sold=sold)) == list(live_banei.USUAL_TICKETS)
    assert "発売の有無" in live_banei.NOTES and "枠単" not in live_banei.USUAL_TICKETS


def test_頭数が足りないレースは_組の表を作らない() -> None:
    race = LiveRace(RACE, "2026-12-29", "ばんえい", 16 * 60 + 20, None)
    horses = pd.DataFrame({"race_id": [RACE] * 4, "horse_no": [1, 2, 3, 4]})
    table = live_banei.OneRaceTables(race, ["単勝"])(horses, 14)
    assert table.empty and list(table.columns) == live_banei.TABLE_COLUMNS


def test_発走の時刻を分に直す() -> None:
    assert list(live_banei.post_minutes(pd.Series(["1405", "2010"]))) == [845, 1210]


def test_モデルの区切りは_四半期の初日() -> None:
    assert [live_banei.quarter_of(day) for day in ("2026-12-29", "2027-01-01", "2027-03-31", "2027-04-01", "2027-09-30")] == ["2026-10-01", "2027-01-01", "2027-01-01", "2027-04-01", "2027-07-01"]
