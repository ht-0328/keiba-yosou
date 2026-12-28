"""券種をまたぐ情報の上限の部品（確率の足し算・重みの決め方・帯ごとの成績）を、架空の値で確かめる。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from 地方の予想の作り直し.analysis import a38_cross_pool as cross


def races(count: int, m: tuple[float, float], q: tuple[float, float], first_wins: int) -> pd.DataFrame:
    """2頭のレースを ``count`` 個。単勝の確率 m・組から読む確率 q。最初の ``first_wins`` レースは1頭目が勝つ。"""
    won = [value for index in range(count) for value in ((1, 0) if index < first_wins else (0, 1))]
    return pd.DataFrame({"race_id": np.repeat(np.arange(count), 2), "m": list(m) * count, "q_trifecta": list(q) * count, "won": won,
                         "win_odds": [2.0, 2.0] * count, "paid": [2.0 * value for value in won]})


def test_重みが1つで1なら_その確率のまま():
    part = races(1, (0.7, 0.3), (0.5, 0.5), 1)
    assert cross.probability(part, ("m",), np.array([1.0])).tolist() == pytest.approx([0.7, 0.3])


def test_当たっているほうの確率に_重みが寄る():
    part = races(100, (0.5, 0.5), (0.8, 0.2), 80)          # 単勝は五分五分と見ているが、実際は 8 割で1頭目が勝つ
    weights = cross.fit(part, ("m", "q_trifecta"))
    assert weights[1] == pytest.approx(1.0, abs=0.05)
    assert cross.log_likelihood(part, cross.probability(part, ("m", "q_trifecta"), weights)) > cross.log_likelihood(part, part["m"].to_numpy())


def test_比の帯は_組から読む確率が高い馬と低い馬を分ける():
    part = races(40, (0.5, 0.5), (0.8, 0.2), 40)
    rows = cross.ratio_rows({"作る": part}, "q_trifecta")
    by_band = {row[0]: row[1:] for row in rows}
    assert by_band["0.00〜0.70"] == ["40", "0.0%", "0.0%", "0.0%"]          # 比 0.4 の馬（2頭目）は1回も勝たない
    assert by_band["1.30〜1.60"][0] == "0"
    assert by_band["1.60〜"] == ["40", "100.0%", "200.0%", "200.0%"]         # 比 1.6 の馬（1頭目）は全部勝つ
