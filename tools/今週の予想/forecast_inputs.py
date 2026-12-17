"""予想の結果に残す、入力の時刻の記録を作る。"""

from __future__ import annotations

from typing import Any

import duckdb

from 共通.as_of_view import BASIS, AsOfView

from 今週の予想.input_times_repository import InputTimesRepository

#: 基準時刻を入れていない予想（ふだんの予想）の、時刻の決め方。
LIVE_BASIS = "予想を作ったときに元DB に入っていた値"


class ForecastInputs:
    """``of`` は、予想の結果の ``inputs`` に入れる辞書を返す。``基準時刻``（基準時刻を入れた接続で予想し直したときだけ。ふだんの予想は None）・
    ``時刻の決め方``・``発表時刻``（入力の名前 → いま見えているいちばん新しい発表時刻。``InputTimesRepository``）。

    例: ふだんの予想は ``{"基準時刻": None, "時刻の決め方": "予想を作ったときに元DB に入っていた値", "発表時刻": {…}}``。
    """

    def of(self, con: duckdb.DuckDBPyConnection, race_id: str) -> dict[str, Any]:
        as_of = AsOfView.current(con)
        return {"基準時刻": as_of.isoformat(timespec="minutes") if as_of else None, "時刻の決め方": BASIS if as_of else LIVE_BASIS,
                "発表時刻": InputTimesRepository(con).read(race_id)}
