"""その日の通知のスレッドの ID を覚える（通知を起動し直しても、同じ日の同じスレッドに続けて出すため）。"""

from __future__ import annotations

import json
from pathlib import Path


class DayThreadStore:
    """``<置き場>/<開催日>-<種類>.json``（``{"thread_id": "…", "name": "…"}``）。種類は「中央競馬」「地方競馬」。"""

    def __init__(self, folder: Path) -> None:
        self._folder = folder

    def load(self, day: str, kind: str) -> str | None:
        """覚えているスレッドの ID。無いか読めなければ None。"""
        path = self._path(day, kind)
        if not path.is_file():
            return None
        try:
            found = json.loads(path.read_text(encoding="utf-8")).get("thread_id")
        except (OSError, ValueError, AttributeError):
            return None
        return str(found) if found else None

    def save(self, day: str, kind: str, thread_id: str, name: str) -> None:
        self._folder.mkdir(parents=True, exist_ok=True)
        self._path(day, kind).write_text(json.dumps({"thread_id": thread_id, "name": name}, ensure_ascii=False), encoding="utf-8")

    def _path(self, day: str, kind: str) -> Path:
        return self._folder / f"{day}-{kind}.json"
