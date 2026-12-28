"""並行記録の台帳に足す「本番の通知」（発走前に実際に通知した判断の読み取り）を確かめる（合成データだけ）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
for folder in (ANALYSIS, ANALYSIS / "parallel"):
    sys.path.insert(0, str(folder))

import base  # noqa: E402
import decision  # noqa: E402
import live_notice  # noqa: E402
import p10_ledger  # noqa: E402
import p11_report  # noqa: E402
import places  # noqa: E402

DAY, RACE, FAILED, MISSING, OTHER = "2026-12-29", "2026122944140401", "2026122944140402", "2026122944140403", "2026122983190501"


def save(folder: Path, race: str, body: dict) -> None:
    (folder / DAY).mkdir(parents=True, exist_ok=True)
    (folder / DAY / f"{race}.json").write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")


def test_通知の記録から_判断を読む(tmp_path: Path) -> None:
    save(tmp_path, RACE, {"対象": "南関東", "文": "文", "種類": "通常", "推奨度": "B", "印": {"3": "◎", "5": "○"}, "買い目": [["枠連", 3, 5, 0, 200], ["単勝", 3, 0, 0, 100]], "根拠": ["期待値"]})
    save(tmp_path, FAILED, {"対象": "南関東", "失敗": "ValueError: 何か"})
    save(tmp_path, OTHER, {"対象": "ばんえい", "文": "文", "種類": "見送り", "推奨度": "－", "印": {"1": "◎"}, "買い目": [], "根拠": ["割安な組が無い"]})
    made, missing = live_notice.decisions(base.SOUTH, {RACE: DAY, FAILED: DAY, MISSING: DAY, OTHER: DAY}, tmp_path)
    assert made == [decision.Decision(RACE, base.SOUTH, {3: "◎", 5: "○"}, [("枠連", 3, 5, 0, 200), ("単勝", 3, 0, 0, 100)], "通常", "B", ["期待値"])]
    assert missing == {FAILED: live_notice.FAILED, MISSING: live_notice.NO_RECORD, OTHER: live_notice.FAILED}          # ほかの対象の記録は、その対象の判断にしない
    banei, _ = live_notice.decisions(base.BANEI, {OTHER: DAY}, tmp_path)
    assert (banei[0].kind, banei[0].bets) == (decision.SKIP, [])


def test_台帳では_始めた日から記録し_決めた方式の次に並べる() -> None:
    before = pd.DataFrame({"方式": [places.MAIN_METHOD], "対象": [base.SOUTH], "開催日": ["2026-12-30"]})
    assert p10_ledger.first_day(live_notice.NAME, base.SOUTH, before, {}) == live_notice.START
    keys = [(places.CURRENT_METHOD, 10), ("案A", 14), (live_notice.NAME, 10), (places.MAIN_METHOD, 14)]
    assert sorted(keys, key=p11_report.order) == [(places.MAIN_METHOD, 14), (live_notice.NAME, 10), (places.CURRENT_METHOD, 10), ("案A", 14)]
