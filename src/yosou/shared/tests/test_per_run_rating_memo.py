"""PerRunRatingMemo（同じ記録から作った出走ごとのレーティングを使い回す）のテスト。"""

from __future__ import annotations

import pandas as pd

from yosou.shared.feature.head_to_head.per_run_rating_memo import PerRunRatingMemo


def _runs(finish: int = 1) -> pd.DataFrame:
    return pd.DataFrame({"race_id": ["r1", "r1"], "horse_id": ["a", "b"], "race_date": pd.to_datetime(["2024-01-01"] * 2),
                         "finish": [finish, 2]})


class _Build:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, runs: pd.DataFrame) -> pd.DataFrame:
        self.calls += 1
        return pd.DataFrame({"rating": [1500.0 + self.calls] * len(runs)})


def test_同じ中身の記録なら作り直さず_違えば作る() -> None:
    memo, build = PerRunRatingMemo(), _Build()
    first = memo.get(_runs(), build)
    again = memo.get(_runs(), build)
    other = memo.get(_runs(finish=3), build)
    assert build.calls == 2
    assert first.equals(again) and not first.equals(other)


def test_返す表は写しなので_書き換えてもとっておいた表は変わらない() -> None:
    memo, build = PerRunRatingMemo(), _Build()
    table = memo.get(_runs(), build)
    table["rating"] = 0.0
    assert memo.get(_runs(), build)["rating"].tolist() == [1501.0, 1501.0]


def test_とっておく数を超えたら古いものから忘れる() -> None:
    memo, build = PerRunRatingMemo(max_entries=1), _Build()
    memo.get(_runs(), build)
    memo.get(_runs(finish=3), build)
    memo.get(_runs(), build)
    assert build.calls == 3
