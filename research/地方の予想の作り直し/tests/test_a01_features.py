"""土台の材料（a01_features）のうち、前の年・前のレースまでの合計を使うものに、今年・自分のレースの結果が入らないこと。架空の値だけを使う。

累計から今回の分を引くと、小数の丸めの誤差に今回の結果が残る。許容のある比べでは見つからないので、完全一致で比べる。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from 地方の予想の作り直し.analysis import a01_features as features

_FIELD = 7


_NAMES = ("today_winner_corner4", "today_winner_post", "today_front_fit", "today_post_fit", "today_races_before")


def _winners(**changed: list[float]) -> pd.DataFrame:
    """同じ日・同じ競馬場の4レースの勝ち馬（7頭立て）の行。``changed`` で列を差し替える。"""
    return pd.DataFrame({"race_date": "20250105", "venue_code": "54", "race_no": [1, 2, 3, 4], "field": _FIELD, "finish": 1, "ran": True,
                         "corner4": [1, 3, 5, 2], "horse_no": [2, 5, 1, 4], **changed})


def _today(frame: pd.DataFrame, race_no: int = 4) -> dict[str, float]:
    """``race_no`` のレースの、当日の傾向の5つの値。"""
    out = {"early_share_mean3": np.full(len(frame), 0.2), "post_share": np.full(len(frame), 0.9)}
    features.day_bias(frame, out)
    row = int(np.flatnonzero(frame["race_no"] == race_no)[0])
    return {name: float(out[name][row]) for name in _NAMES}


def test_当日の傾向は_2つ前までのレースの勝ち馬の平均() -> None:
    made = _today(_winners())
    assert made["today_winner_corner4"] == (1 / 7 + 3 / 7) / 2 and made["today_winner_post"] == (2 / 7 + 5 / 7) / 2 and made["today_races_before"] == 2


def test_当日の傾向は_自分と直前のレースの勝ち馬を変えても1桁も動かない() -> None:
    made = [_today(_winners(corner4=[1, 3, place, other], horse_no=[2, 5, other, place])) for place in range(1, _FIELD + 1) for other in (1, 4, 7)]
    assert all(other == made[0] for other in made[1:])


def test_当日の傾向は_直前のレースの結果が届いていなくても同じ値() -> None:
    frame = _winners()
    assert _today(frame[frame["race_no"] != 3].reset_index(drop=True)) == _today(frame)


def test_1レース目と2レース目は_使えるレースが無いので_数が0で平均は欠損() -> None:
    for race_no in (1, 2):
        made = _today(_winners(), race_no)
        assert made["today_races_before"] == 0 and np.isnan([made[name] for name in _NAMES[:4]]).all()


def test_4コーナーの位置の無い勝ち馬は_位置取りの平均に数えない() -> None:
    made = _today(_winners(corner4=[np.nan, 3, 5, 2]))
    assert made["today_winner_corner4"] == 3 / 7 and made["today_winner_post"] == (2 / 7 + 5 / 7) / 2 and made["today_races_before"] == 2


def test_基準のタイムの合計は_今年の時計を変えても1桁も動かない() -> None:
    def before(this_year: float) -> list[float]:
        yearly = pd.DataFrame({"unit": ["a", "a", "a", "b"], "year": [2019, 2020, 2021, 2021], "n": [31, 37, 41, 50],
                               "s": [31 * 95.3, 37 * 95.1, 41 * this_year, 50 * 80.0], "ss": [31 * 95.3 ** 2, 37 * 95.1 ** 2, 41 * this_year ** 2, 50 * 80.0 ** 2]})
        return features.totals_before(yearly).iloc[2].tolist()

    made = [before(this_year) for this_year in (90.0, 94.7, 95.9, 96.1, 101.3)]
    assert made[0] == [68, 31 * 95.3 + 37 * 95.1, 31 * 95.3 ** 2 + 37 * 95.1 ** 2]
    assert all(other == made[0] for other in made[1:])
