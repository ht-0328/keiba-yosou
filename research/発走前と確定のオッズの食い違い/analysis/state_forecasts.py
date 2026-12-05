"""通知が予想したレースの、オッズの状態ごとの予想。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from 今週の予想.forecast_store import ForecastStore

from .notified_race import NotifiedRace
from .notified_races import NotifiedRaces
from .odds_state import OddsState

#: 通知が残した予想そのもの（予想し直していない）の呼び名。
RECORDED = "通知の記録"


@dataclass(frozen=True)
class StateForecasts:
    """``races`` は、どの状態の予想もそろったレース。``by_state`` は状態の名前 → ``races`` と同じ並びの予想（先頭は ``RECORDED``）。
    ``missing`` は状態の名前 → 予想の無かったレースの数（障害レースなど、予想し直せなかったもの）。"""

    races: list[NotifiedRace]
    by_state: dict[str, list[dict[str, Any]]]
    missing: dict[str, int]

    @classmethod
    def read(cls, notified: NotifiedRaces, root: Path, targets: Sequence[NotifiedRace] | None = None) -> StateForecasts:
        """``root`` の下に、状態の名前のフォルダがあるものだけを読む（まだ予想し直していない状態は比べない）。
        ``targets`` は対象のレース（``TargetRaces.load``）。渡さなければ、通知のレースの全部。"""
        races = notified.read() if targets is None else list(targets)
        stores = {state.label: ForecastStore(Path(root) / state.label) for state in OddsState if (Path(root) / state.label).is_dir()}
        loaded = {label: {race.rid: store.load(race.rid) for race in races} for label, store in stores.items()}
        complete = [race for race in races if all(found[race.rid] is not None for found in loaded.values())]
        by_state = {RECORDED: [notified.forecast(race) for race in complete],
                    **{label: [found[race.rid] for race in complete] for label, found in loaded.items()}}
        missing = {label: sum(1 for forecast in found.values() if forecast is None) for label, found in loaded.items()}
        return cls(complete, by_state, missing)

    def of(self, label: str) -> list[dict[str, Any]]:
        """その状態の予想。予想し直していない状態は空。"""
        return self.by_state.get(label, [])
