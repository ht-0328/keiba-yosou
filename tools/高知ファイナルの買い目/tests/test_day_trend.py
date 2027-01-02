"""その日の、2つ前までのレースだけから作る材料（DayTrend・TrainerForm・same_day）のテスト。架空の値だけを使う。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from 高知ファイナルの買い目.day_trend import DayTrend
from 高知ファイナルの買い目.same_day import totals_before
from 高知ファイナルの買い目.trainer_form import TrainerForm

#: 1日4レース・4頭。はじめの2レースの、1着から4着までの馬の4コーナーの位置（頭数に対する割合）。
_CORNERS: tuple[tuple[float, ...], ...] = ((0.1, 0.2, 0.3, 0.9), (0.7, 0.1, 0.4, 0.9))
#: 直前のレース（3R）と自分のレース（4R）に入れてみる、いろいろな結果。
_RESULTS: tuple[tuple[float, ...], ...] = ((0.0, 0.0, 0.0, 0.0), (0.3, 0.6, 0.9, 0.1), (0.77, 0.11, 0.37, 0.2), (1.0, 0.9, 0.8, 0.1))
_DAY = pd.Timestamp("2025-01-05")


def _runs(*late: tuple[float, ...]) -> pd.DataFrame:
    """はじめの2レースのあとに、4コーナーの位置が ``late`` のレースを続けた、1日ぶんの走。騎手と調教師は、着順の番号の人。"""
    rows = [{"race_date": _DAY, "race_no": float(race_no), "finish": place, "c4rel": corner, "c1rel": corner, "frame_no": place, "popularity": place,
             "jockey_code": f"J{place}", "trainer_code": f"T{place}", "win": int(place == 1), "top3": int(place <= 3), "c4rel_m3": 0.5}
            for race_no, corners in enumerate((*_CORNERS, *late), 1) for place, corner in enumerate(corners, 1)]
    return pd.DataFrame(rows)


def _last(table: pd.DataFrame, columns: list[str]) -> tuple[float, ...]:
    """いちばん後ろのレース（4R）の、1着の馬の行の値。"""
    return tuple(table.loc[table["race_no"] == 4, columns].iloc[0])


def test_その日の傾向は_自分のレースと直前のレースの結果を変えても1桁も動かない() -> None:
    """累計から後ろのレースの分を引くと、小数の丸めの誤差にその結果が残る（完全一致で比べる）。"""
    columns = ["day_c4", "day_c1", "day_win_c4", "bias_fit", "day_races"]
    made = {_last(DayTrend().build(_runs(previous, own)), columns) for previous in _RESULTS for own in _RESULTS}
    first, second = sum(_CORNERS[0][:3]), sum(_CORNERS[1][:3])
    mean = (first + second) / 6
    assert made == {(mean, mean, (0.1 + 0.7) / 2, -abs(0.5 - mean), 2.0)}


def test_その日の傾向は_直前のレースの行が無くても_有るときと同じ() -> None:
    """本番では、直前のレースの結果がまだ届いていないと、その行が表に無い。"""
    columns = ["day_races", "day_c4", "day_frame", "day_pop", "day_fav_win", "jday_win", "jday_top3", "jday_n", "bias_fit", "frame_fit"]
    runs = _runs(_RESULTS[1], _RESULTS[2])
    assert _last(DayTrend().build(runs), columns) == _last(DayTrend().build(runs[runs["race_no"] != 3]), columns)


def test_騎手と調教師のその日の成績は_2つ前までのレースだけを数える() -> None:
    runs = _runs(_RESULTS[1], _RESULTS[2])
    days = pd.concat([runs.assign(race_date=_DAY - pd.Timedelta(days=7)), runs], ignore_index=True)          # 前の週の同じ番号のレースは、数えない
    jockey, trainer = DayTrend().build(days), TrainerForm().build(days)
    for table, names in ((jockey, ["jday_win", "jday_top3", "jday_n"]), (trainer, ["tday_win", "tday_top3", "tday_n"])):
        today = table[table["race_date"] == _DAY].set_index(["race_no", "finish"])[names]
        assert today.loc[(4, 1)].tolist() == [2, 2, 2] and today.loc[(4, 4)].tolist() == [0, 0, 2]          # 1R と 2R の分
        assert today.loc[(3, 1)].tolist() == [1, 1, 1]          # 1R の分
        assert today.loc[(2, 1)].tolist() == [0, 0, 0] == today.loc[(1, 1)].tolist()


def test_2つ前までの合計は_行の並びに関係なく_元の行の順で返す() -> None:
    rows = pd.DataFrame({"race_date": [_DAY] * 5, "race_no": [5.0, 1.0, 4.0, 2.0, 3.0], "x": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=[10, 11, 12, 13, 14])
    found = totals_before(rows, ["race_date"], ["x"])
    assert found.index.tolist() == rows.index.tolist()
    assert found["x"].tolist() == [2.0 + 4.0 + 5.0, 0.0, 2.0 + 4.0, 0.0, 2.0]
    assert np.isfinite(found["x"]).all()
