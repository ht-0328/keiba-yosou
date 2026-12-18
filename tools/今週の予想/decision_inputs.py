"""判断に使った入力（そのときの全頭の値）を、通知の記録に残せる形で取り出す。"""

from __future__ import annotations

from typing import Any

from 今週の予想 import forecast_columns as columns
from 今週の予想.corrected_win import corrected_win

#: 馬ごとに残す項目（予想の JSON の馬の項目の名前のまま）。型・印・買い目の判定と、候補案の比べに使う値。
HORSE_KEYS: tuple[str, ...] = (
    columns.HORSE_NO, columns.POPULARITY, columns.WIN_ODDS, columns.PLACE_ODDS_LOW, columns.PLACE_ODDS_HIGH, columns.PROBABILITY,
    columns.WIN_PROBABILITY, columns.OWN_WIN_PROBABILITY, columns.OWN_PROBABILITY, columns.MARKET_WIN, columns.MARKET_TOP3,
    columns.OUT_PROBABILITY, columns.MARKET_OUT, columns.DANGER_SCORE, columns.DANGER_LINE, columns.UNRATED, "style",
)
#: 馬ごとの項目に足す、直した1着の確率の名前。
CORRECTED = "corrected"


class DecisionInputs:
    """予想の JSON は、同じレースを予想し直すたびに上書きされる。通知のときの値をあとで読めるように、判断に使った値だけを取り出す。

    ``of`` の戻り値は、``時点``・``予想を作った時刻``・``クラス``・``3連複の荒れ具合``・``配当率``・``入力の時刻``（予想の JSON の
    ``inputs``。オッズの発表時刻など。無ければ None）・``出走できる馬番``（馬番のある馬。小さい順）・``馬``（馬ごとの項目 ``HORSE_KEYS`` と、
    直した1着の確率 ``corrected``）。

    例: 2頭のレースなら ``{"時点": "当日", …, "出走できる馬番": [1, 2], "馬": [{"horse_no": 1, "win_odds": 2.4, …}, {…}]}``。
    """

    def of(self, forecast: dict[str, Any]) -> dict[str, Any]:
        corrected = corrected_win(forecast)
        horses = [horse for horse in forecast.get("horses") or [] if horse.get(columns.HORSE_NO) is not None]
        horses = sorted(horses, key=lambda horse: int(horse[columns.HORSE_NO]))
        header = forecast.get("header") or {}
        return {"時点": forecast.get("timing"), "予想を作った時刻": forecast.get("made_at"), "クラス": header.get("クラス"),
                "3連複の荒れ具合": forecast.get(columns.TRIO_UPSET), "配当率": forecast.get("payout_rate"), "入力の時刻": forecast.get("inputs"),
                "出走できる馬番": [int(horse[columns.HORSE_NO]) for horse in horses],
                "馬": [{**{key: horse.get(key) for key in HORSE_KEYS}, CORRECTED: corrected.get(int(horse[columns.HORSE_NO]))} for horse in horses]}
