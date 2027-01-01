"""土台の材料（a01_features）のうち、前の年・前のレースまでの合計を使うものに、今年・自分のレースの結果が入らないこと。架空の値だけを使う。

累計から今回の分を引くと、小数の丸めの誤差に今回の結果が残る。許容のある比べでは見つからないので、完全一致で比べる。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from 地方の予想の作り直し.analysis import a01_features as features

_FIELD = 7


def _today(last_corner: int, last_post: int) -> dict[str, np.ndarray]:
    """同じ日・同じ競馬場の 3レースの勝ち馬（7頭立て）から作った当日の傾向。最後のレースの勝ち馬の位置だけを変える。"""
    frame = pd.DataFrame({"race_date": "20250105", "venue_code": "54", "race_no": [1, 2, 3], "field": _FIELD, "finish": 1, "ran": True,
                          "corner4": [1, 3, last_corner], "horse_no": [2, 5, last_post]})
    out = {"early_share_mean3": np.full(3, 0.2), "post_share": np.full(3, 0.9)}
    features.day_bias(frame, out)
    return out


def test_当日の傾向は_自分のレースの勝ち馬を変えても1桁も動かない() -> None:
    names = ("today_winner_corner4", "today_winner_post", "today_front_fit", "today_post_fit", "today_races_before")
    made = [{name: out[name][2] for name in names} for out in (_today(place, place) for place in range(1, _FIELD + 1))]
    assert made[0]["today_winner_corner4"] == (1 / 7 + 3 / 7) / 2 and made[0]["today_winner_post"] == (2 / 7 + 5 / 7) / 2 and made[0]["today_races_before"] == 2
    assert all(other == made[0] for other in made[1:])


def test_基準のタイムの合計は_今年の時計を変えても1桁も動かない() -> None:
    def before(this_year: float) -> list[float]:
        yearly = pd.DataFrame({"unit": ["a", "a", "a", "b"], "year": [2019, 2020, 2021, 2021], "n": [31, 37, 41, 50],
                               "s": [31 * 95.3, 37 * 95.1, 41 * this_year, 50 * 80.0], "ss": [31 * 95.3 ** 2, 37 * 95.1 ** 2, 41 * this_year ** 2, 50 * 80.0 ** 2]})
        return features.totals_before(yearly).iloc[2].tolist()

    made = [before(this_year) for this_year in (90.0, 94.7, 95.9, 96.1, 101.3)]
    assert made[0] == [68, 31 * 95.3 + 37 * 95.1, 31 * 95.3 ** 2 + 37 * 95.1 ** 2]
    assert all(other == made[0] for other in made[1:])
