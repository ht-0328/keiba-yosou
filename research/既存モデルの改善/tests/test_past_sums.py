"""experiments の材料のうち、前の年・前のレースまでの合計を使うものに、今年・自分のレースの結果が入らないこと。架空の値だけを使う。

累計から今回の分を引くと、小数の丸めの誤差に今回の結果が残る。許容のある比べでは見つからないので、完全一致で比べる。
"""

from __future__ import annotations

import pandas as pd
import pytest

from 既存モデルの改善.analysis.experiments import SpeedFigureFeatures, TrackBiasFeatures
from 既存モデルの改善.analysis.experiments.track_bias_features import EARLIER_RACES, FRONT_BIAS, INSIDE_BIAS


def _day(last_corner: int) -> pd.DataFrame:
    """同じ日・同じ競馬場・芝の 3レース（7頭立て）の3着以内の馬。最後のレースの4コーナーの順位だけを変える。"""
    rows = [{"race_id": f"R{race_no}", "horse_id": f"H{race_no}{place}", "race_date": "2024-04-06", "venue_code": "06", "surface": "芝",
             "race_no": race_no, "field_size": 7, "horse_no": place + race_no, "finish": place, "corner4": corner}
            for race_no, corner in ((1, 1), (2, 3), (3, last_corner)) for place in (1, 2, 3)]
    return pd.DataFrame(rows)


def test_当日の傾向は_自分のレースの結果を変えても1桁も動かない() -> None:
    made = [TrackBiasFeatures().build(_day(corner)).query("race_id == 'R3'")[[EARLIER_RACES, FRONT_BIAS, INSIDE_BIAS]].iloc[0].tolist() for corner in range(1, 8)]
    assert made[0][0] == 2.0 and made[0][1] == pytest.approx((1 / 7 + 3 / 7) / 2)
    assert all(other == made[0] for other in made[1:])


def test_標準タイムは_今年の時計を変えても1桁も動かない() -> None:
    def standard(this_year: float) -> float:
        yearly = pd.DataFrame({"venue_code": "06", "surface": "芝", "distance_m": 1600, "condition_code": "1",
                               "year": [2021, 2022, 2023], "median": [95.3, 95.1, this_year], "runs": [31, 37, 41]})
        return SpeedFigureFeatures()._prior_standard(yearly).set_index("year").loc[2023, "standard"]

    made = {standard(this_year) for this_year in (90.0, 94.7, 95.9, 96.1, 101.3)}
    assert made == {(95.3 * 31 + 95.1 * 37) / 68}
