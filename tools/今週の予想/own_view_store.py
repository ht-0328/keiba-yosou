"""見立て（オッズを見ない予想。木曜の時点のモデルの予測）を、レースごとに保存して読む。"""

from __future__ import annotations

import json
from pathlib import Path

from 今週の予想.forecast_store import DEFAULT_FOLDER

#: 見立てを置くフォルダの名前（開催日のフォルダの下）。
_SUBFOLDER = "見立て"


class OwnViewStore:
    """``<置き場所>/<開催日>/見立て/<rid>.json`` に、馬番 →（1着の確率, 3着以内の確率）を書く・読む。

    見立ては出走馬・騎手・斤量・過去走などで決まり、オッズや当日の馬体重では変わらない。朝の予想（前日・当日の時点）で1回出して保存し、
    発走前の通知の予想は読むだけにする（通知の予想の秒数を延ばさないため）。置き場所は予想の置き場所（``ForecastStore``）と同じ。
    """

    def __init__(self, folder: Path = DEFAULT_FOLDER) -> None:
        self._folder = Path(folder)

    def read(self, race_id: str) -> dict[int, tuple[float, float]] | None:
        """保存した見立て。無ければ None。"""
        path = self._path(race_id)
        if not path.is_file():
            return None
        saved = json.loads(path.read_text(encoding="utf-8"))
        return {int(number): (float(win), float(top3)) for number, (win, top3) in saved["horses"].items()}

    def exists(self, race_id: str) -> bool:
        """保存した見立てがあるか（中身は読まない。発走前の通知が、先に作っておくレースを選ぶのに使う）。"""
        return self._path(race_id).is_file()

    def write(self, race_id: str, view: dict[int, tuple[float, float]]) -> Path:
        """見立てを書く（前のものがあれば置き換える）。"""
        path = self._path(race_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        body = {"rid": race_id, "horses": {str(number): [win, top3] for number, (win, top3) in sorted(view.items())}}
        path.write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
        return path

    def _path(self, race_id: str) -> Path:
        day = f"{race_id[:4]}-{race_id[4:6]}-{race_id[6:8]}"
        return self._folder / day / _SUBFOLDER / f"{race_id}.json"
