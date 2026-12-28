"""親がもう開けた最後の評価の期間を、監査で読むための確かめ。

門（final_gate.open_once）は呼ばず、記録も増やさない。「開けた記録.csv」にその対象があり、今の「決めた方式」の指紋が記録と同じときだけ、この処理の中で読めるようにする。
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import final_gate


def confirm(target: str, folder: Path = final_gate.FOLDER) -> str:
    mark = hashlib.sha256(final_gate.plan_file(target, folder).read_bytes()).hexdigest()[:16]
    log = folder / "開けた記録.csv"
    marks = {row[2] for row in (line.split(",") for line in log.read_text(encoding="utf-8").splitlines()) if row[1] == target} if log.exists() else set()
    if marks != {mark}:
        raise PermissionError(f"{target} は、まだ開けていないか、開けたあとに方式の文書が変わっています（記録 {marks or 'なし'}・今 {mark}）")
    final_gate._opened.add(target)
    return mark
