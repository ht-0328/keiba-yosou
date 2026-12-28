"""本番の通知（発走前に、決めた方式で作って実際に通知した判断）を、通知の記録（JSON）から読んで、判断の形にする。読むだけで、通知の置き場には何も書かない。

- 記録は reports/発走前の通知/地方4対象/<開催日>/<race_id>.json（analysis/live/decide.py が書く）。
- 並行記録の「決めた方式（届いた分）」の 10 分前と同じ部品で作っているので、同じレースで買い目が同じになるはず。違うレースは、
  発走前に手元にあった材料（その日の速報・届いていた発表）が、あとから作った表と違ったレース。台帳に並べて、ずれを見張る。
- 記録の無いレース（パソコンが止まっていた・通知が間に合わなかった・判断が失敗して、これまでの予想を通知した）は「作れない」。
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import places
import base
import decision

NAME, MINUTES = "本番の通知", 10
#: 本番の通知を始めた日（これより前のレースは、台帳に「作れない」で並べない）。
START = "2026-12-29"
NOTIFY = base.PROJECT / "reports" / "発走前の通知" / "地方4対象"
NO_RECORD, FAILED = "通知の記録が無い", "判断が失敗して、これまでの予想を通知した"


def one(target: str, race_id: str, body: dict) -> decision.Decision | None:
    """1レースの記録から、判断を作る。その対象の判断でなければ None。"""
    if body.get("対象") != target or body.get("失敗") or not body.get("文"):
        return None
    marks = {int(number): mark for number, mark in body["印"].items()}
    bets = [(bet[0], int(bet[1]), int(bet[2]), int(bet[3]), int(bet[4])) for bet in body["買い目"]]
    return decision.Decision(race_id, target, marks, bets, body["種類"], body["推奨度"], list(body["根拠"]))


def decisions(target: str, races: Mapping[str, str], folder: Path = NOTIFY) -> tuple[list[decision.Decision], dict[str, str]]:
    """``races``（race_id → 開催日）の、（判断, 記録の無いレース → 理由）。"""
    made, missing = [], {}
    for race, day in races.items():
        path = folder / day / f"{race}.json"
        if not path.exists():
            missing[race] = NO_RECORD
            continue
        found = one(target, race, json.loads(path.read_text(encoding="utf-8")))
        if found is None:
            missing[race] = FAILED
            continue
        made.append(found)
    return made, missing
