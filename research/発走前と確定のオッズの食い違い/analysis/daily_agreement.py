"""◎ が同じだったレースの数を、開催日ごとに並べる。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .notified_race import NotifiedRace
from .race_gap import RaceGap


class DailyAgreement:
    """``rows`` は、開催日ごとの行（辞書）。列は、比べる組の名前 → ``◎ が同じレース/その日のレース``。

    予想し直しが通知の記録を再現できているかを、開催日ごとに見るのに使う（通知のあとにモデルや決まりを直した開催日だけ、同じ割合が下がる）。
    ``gaps`` の並びは ``races`` と同じ順。
    """

    def rows(self, races: Sequence[NotifiedRace], gaps: Mapping[str, Sequence[RaceGap]]) -> list[dict[str, Any]]:
        days = sorted({race.day for race in races})
        return [self._row(day, [index for index, race in enumerate(races) if race.day == day], gaps) for day in days]

    @staticmethod
    def _row(day: Any, indexes: Sequence[int], gaps: Mapping[str, Sequence[RaceGap]]) -> dict[str, Any]:
        counts = {label: f"{sum(found[index].same_top for index in indexes)}/{len(indexes)}" for label, found in gaps.items()}
        return {"開催日": str(day), "レース": len(indexes), **counts}
