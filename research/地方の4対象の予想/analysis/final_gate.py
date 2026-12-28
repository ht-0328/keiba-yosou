"""最後の評価の期間を、対象ごとに1回だけ開ける門。

開けるには、先に「決めた方式」（形・線・買う時刻・モデルの作り方）を ``最後の評価/決めた方式-<対象>.md`` に書いておく。
``open_once(対象, だれが)`` は、その文書の指紋と時刻を記録に残す。同じ対象を2回目に開けようとすると止まる（方式を直して数え直すことを防ぐ）。
同じ方式の表を作り直すだけのときは ``again=True``（文書の指紋が前と同じときだけ通る）。
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path

import base

FOLDER = base.REPORTS / "最後の評価"
_opened: set[str] = set()


def plan_file(target: str, folder: Path = FOLDER) -> Path:
    return folder / f"決めた方式-{target}.md"


def open_once(target: str, who: str, again: bool = False, folder: Path = FOLDER) -> None:
    plan = plan_file(target, folder)
    if not plan.exists() or not plan.read_text(encoding="utf-8").strip():
        raise PermissionError(f"先に方式を書いてください: {plan}")
    mark = hashlib.sha256(plan.read_bytes()).hexdigest()[:16]
    log = folder / "開けた記録.csv"
    past = [line.split(",") for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    marks = [row[2] for row in past if row[1] == target]
    if marks and not (again and set(marks) == {mark}):
        raise PermissionError(f"{target} の最後の評価は、もう開けてあります（{len(marks)} 回）")
    with log.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(f"{datetime.now():%Y-%m-%d %H:%M:%S},{target},{mark},{who}\n")
    _opened.add(target)


def check(target: str) -> None:
    """最後の評価の期間を読む部品が、読む前に呼ぶ。"""
    if target not in _opened:
        raise PermissionError(f"{target} の最後の評価の期間は、門（final_gate.open_once）を通してから読みます")
