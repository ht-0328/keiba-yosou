"""通知には出さずに、今の決まりと並べて記録する候補案をまとめて作る。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from 今週の予想 import full_field_type_candidate, place_only_candidate
from 今週の予想.full_field_type_candidate import FullFieldTypeCandidate
from 今週の予想.place_only_candidate import PlaceOnlyCandidate
from 今週の予想.typed_forecast import TypedForecast

#: 候補案の決まりの版。線や案の中身を変えたら上げる（比べる期間を版ごとに分けるため）。
CANDIDATE_VERSION = 1
#: 記録に入れる、候補案の版の鍵と、作れなかった候補案の理由の鍵。
VERSION_KEY, FAILURE_KEY = "候補案の版", "作れなかった理由"


class CandidatePlans:
    """採るかどうかを決める前の案は、通知の内容を変えずに、同じ瞬間の同じ入力で、今の決まりと並べて記録する（通知の記録の「候補案」）。
    結果が出たあとで、同じレースで今の決まりと比べる（道具「候補案の比較」）。

    ``of`` は 候補案の名前 → その記録 と、候補案の版。型を判定できなかったレースは、比べるものが無いので版だけ。
    1つの候補案を作れなくても通知は止めず、その候補案の記録に理由だけを残す。
    """

    def of(self, forecast: dict[str, Any], current: TypedForecast, styles: Mapping[int, str] | None = None) -> dict[str, Any]:
        if not current.race_type.judged:
            return {VERSION_KEY: CANDIDATE_VERSION}
        makers = {full_field_type_candidate.NAME: lambda: FullFieldTypeCandidate().of(forecast, current, styles),
                  place_only_candidate.NAME: lambda: PlaceOnlyCandidate().of(forecast, current)}
        return {VERSION_KEY: CANDIDATE_VERSION, **{name: self._made(make) for name, make in makers.items()}}

    @staticmethod
    def _made(make) -> dict[str, Any]:
        try:
            return make()
        except Exception as error:  # noqa: BLE001 — 候補案は記録だけのもの。作れなくても通知は続ける
            return {FAILURE_KEY: f"{type(error).__name__}: {error}"}
