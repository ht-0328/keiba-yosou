"""その日の成績を投稿したかの記録（投稿した文を、開催日ごとのファイルに残す）。"""

from __future__ import annotations

from pathlib import Path


class PostedResults:
    """``<置き場所>/<名前><開催日>.md`` があれば、その開催日の成績は投稿済み。中身は投稿した文。
    朝にさかのぼって投稿する日（``DayClosing.catch_up``）を、このファイルが無い日として決める。
    ``keep`` が偽なら書かない（``--dry-run``。画面に出しただけの日を、投稿済みにしないため）。"""

    def __init__(self, folder: Path, name: str, *, keep: bool = True) -> None:
        self._folder = Path(folder)
        self._name = name
        self._keep = keep

    def has(self, day: str) -> bool:
        return self._path(day).is_file()

    def add(self, day: str, text: str) -> None:
        if not self._keep:
            return
        self._folder.mkdir(parents=True, exist_ok=True)
        self._path(day).write_text(text + "\n", encoding="utf-8", newline="\n")

    def _path(self, day: str) -> Path:
        return self._folder / f"{self._name}{day}.md"
