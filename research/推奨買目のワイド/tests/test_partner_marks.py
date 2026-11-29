"""研究「推奨買目のワイド」の PartnerMarks（◎ の入り方と相手の印の分け方）のテスト。値は架空。"""

from __future__ import annotations

import pandas as pd

from 推奨買目のワイド.analysis.partner_marks import MARKED, STRONG, UNMARKED, PartnerMarks


def _horses() -> pd.DataFrame:
    marks = {3: "◎", 9: "○", 12: "注", 5: "－", 7: "消"}
    return pd.DataFrame({"race_id": "r1", "horse_no": list(marks), "mark": list(marks.values())})


def test_本命の相手の印で分け_印の馬だけの組を推奨にする() -> None:
    combos = pd.DataFrame({"race_id": ["r1"] * 5, "h1": [3, 12, 5, 9, 3], "h2": [9, 3, 3, 12, 7]})
    attached = PartnerMarks(_horses()).attach(combos)
    assert attached["has_top"].tolist() == [True, True, True, False, True]
    assert attached["partner"].tolist() == [STRONG, MARKED, UNMARKED, "", UNMARKED]
    assert attached["recommended"].tolist() == [True, True, False, False, False]


def test_3頭の組は相手の2頭がどちらも印の馬のときだけ推奨() -> None:
    combos = pd.DataFrame({"race_id": ["r1"] * 2, "h1": [3, 3], "h2": [9, 9], "h3": [12, 5]})
    attached = PartnerMarks(_horses()).attach(combos)
    assert attached["recommended"].tolist() == [True, False]
    assert attached["partner"].tolist() == [MARKED, UNMARKED]
