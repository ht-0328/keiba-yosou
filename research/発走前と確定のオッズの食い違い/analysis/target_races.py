"""比べる対象のレースの一覧を、ファイルに書く・読む。"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from .folders import TARGETS
from .notified_race import NotifiedRace


class TargetRaces:
    """対象のレース（``TargetFinder.find``）を ``<置き場所>/対象のレース.json`` にとっておく。

    写しの DB は状態にそろえると確定の断面が消える・書き換わるので、対象は手を入れる前に1回だけ決めて、
    そろえる・予想し直す・比べるのどれも、同じ一覧を読む。
    """

    def __init__(self, path: Path = TARGETS) -> None:
        self._path = Path(path)

    def save(self, races: Sequence[NotifiedRace]) -> Path:
        rows = [{"rid": race.rid, "made_at": race.made_at.isoformat(), "post": race.post.isoformat(), "seen": race.seen} for race in races]
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
        return self._path

    def load(self) -> list[NotifiedRace]:
        """まだ決めていなければ ``FileNotFoundError``。"""
        if not self._path.is_file():
            raise FileNotFoundError(f"対象のレースの一覧がありません。先に targets.py を動かしてください: {self._path}")
        rows = json.loads(self._path.read_text(encoding="utf-8"))
        return [NotifiedRace(row["rid"], datetime.fromisoformat(row["made_at"]), datetime.fromisoformat(row["post"]), row["seen"]) for row in rows]
