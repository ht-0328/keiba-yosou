"""DayTrend（その日の、そのレースより前のレースだけから作る傾向）のテスト。架空の値だけを使う。"""

from __future__ import annotations

import pandas as pd

from 高知ファイナルの買い目.day_trend import DayTrend

#: 1日3レース・4頭。レースごとの、1着から4着までの馬の4コーナーの位置（頭数に対する割合）。
_CORNERS: tuple[tuple[float, ...], ...] = ((0.1, 0.2, 0.3, 0.9), (0.7, 0.1, 0.4, 0.9))


def _runs(last: tuple[float, ...]) -> pd.DataFrame:
    """最後のレースの4コーナーの位置だけを ``last`` にした、1日ぶんの走。"""
    rows = [{"race_date": "2025-01-05", "race_no": race_no, "finish": place, "c4rel": corner, "c1rel": corner, "frame_no": place, "popularity": place,
             "jockey_code": f"J{place}", "win": int(place == 1), "top3": int(place <= 3), "c4rel_m3": 0.5}
            for race_no, corners in enumerate((*_CORNERS, last), 1) for place, corner in enumerate(corners, 1)]
    return pd.DataFrame(rows)


def test_その日の傾向は_自分のレースの結果を変えても1桁も動かない() -> None:
    """累計から自分のレースの分を引くと、小数の丸めの誤差に自分のレースの結果が残る（完全一致で比べる）。"""
    columns = ["day_c4", "day_c1", "day_win_c4", "bias_fit"]
    made = {tuple(table.loc[table["race_no"] == 3, columns].iloc[0])
            for table in (DayTrend().build(_runs(last)) for last in ((0.0, 0.0, 0.0, 0.0), (0.3, 0.6, 0.9, 0.1), (0.77, 0.11, 0.37, 0.2), (1.0, 0.9, 0.8, 0.1)))}
    first, second = sum(_CORNERS[0][:3]), sum(_CORNERS[1][:3])
    mean = (first + second) / 6
    assert made == {(mean, mean, (0.1 + 0.7) / 2, -abs(0.5 - mean))}
