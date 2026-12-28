"""上限を条件ごとに数える分析の部品（成績のまとめ・帯ごとの行）を、架空の値で確かめる。"""

from __future__ import annotations

import pandas as pd

from 地方の予想の作り直し.analysis import a37_ceiling_segments as segments


def bets(count: int, paid: float, span: str, odds: float = 5.0) -> pd.DataFrame:
    return pd.DataFrame({"paid": [paid] * count, "span": span, "win_odds": odds})


def test_点数が少ないときは_回収率を出さない():
    assert segments.cells(bets(29, 2.0, segments.SPANS[0])) == ["29", "－", "－", "－"]


def test_回収率は払戻の平均_上位5件を除くと下がる():
    part = pd.concat([bets(35, 0.0, segments.SPANS[0]), bets(5, 8.0, segments.SPANS[0])])
    assert segments.cells(part) == ["40", "12.5%", "100.0%", "0.0%"]


def test_前の期間と後の期間を並べる():
    part = pd.concat([bets(40, 1.0, segments.SPANS[0]), bets(40, 2.0, segments.SPANS[1])])
    assert segments.both(part) == ["40", "100.0%", "100.0%", "100.0%", "40", "100.0%", "200.0%", "200.0%"]


def test_帯は下の端を含み_上の端を含まない():
    part = pd.concat([bets(40, 1.0, segments.SPANS[0], odds=3.0), bets(40, 1.0, segments.SPANS[0], odds=5.0)])
    rows = segments.banded(part, "win_odds", (1, 3, 5, 999), " 倍")
    assert [row[0] for row in rows] == ["1〜3 倍", "3〜5 倍", "5 倍以上"]
    assert [row[1] for row in rows] == ["0", "40", "40"]
