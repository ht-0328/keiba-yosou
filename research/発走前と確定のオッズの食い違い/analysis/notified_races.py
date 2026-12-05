"""発走前の通知が残した予想の記録から、発走の直前に作られた当日の予想を集める。"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from 今週の予想.forecast_store import DEFAULT_FOLDER

from .notified_race import NotifiedRace

#: 当日の時点の予想の、記録の中での呼び名。
_RACE_DAY = "当日"
#: 予想を作った時刻が、発走の何分前の範囲なら通知の予想とみなすか（通知は 10分前に始めて 1〜2分で作る）。
GAP_MINUTES: tuple[float, float] = (5.0, 15.0)


class NotifiedRaces:
    """``<置き場所>/<開催日>/<rid>.json`` のうち、当日の予想で、発走の ``GAP_MINUTES`` の範囲に作られたものを集める。

    同じレースの記録は上書きされるので、発走のあとに作り直したレース（作った時刻が発走より後）や、朝にまとめて作ったままの
    レース（発走の何時間も前）は、通知のときの材料が分からない。それらは入れない。
    """

    def __init__(self, folder: Path = DEFAULT_FOLDER) -> None:
        self._folder = Path(folder)

    def read(self) -> list[NotifiedRace]:
        """rid の順。"""
        races = [self._race(json.loads(path.read_text(encoding="utf-8"))) for path in self._paths()]
        return [race for race in races if race is not None]

    def forecast(self, race: NotifiedRace) -> dict[str, Any]:
        """そのレースの記録（予想の JSON）。"""
        path = self._folder / race.day.isoformat() / f"{race.rid}.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def _paths(self) -> list[Path]:
        return sorted(path for path in self._folder.glob("????-??-??/*.json") if path.stem.isdigit())

    def _race(self, forecast: dict[str, Any]) -> NotifiedRace | None:
        header = forecast.get("header") or {}
        if forecast.get("timing") != _RACE_DAY or not forecast.get("made_at") or not header.get("発走"):
            return None
        made_at = datetime.fromisoformat(str(forecast["made_at"])).replace(tzinfo=None)
        post = datetime.fromisoformat(f"{header['日付']}T{header['発走']}")
        gap = (post - made_at).total_seconds() / 60
        if not GAP_MINUTES[0] <= gap <= GAP_MINUTES[1]:
            return None
        return NotifiedRace(str(forecast["rid"]), made_at, post)
