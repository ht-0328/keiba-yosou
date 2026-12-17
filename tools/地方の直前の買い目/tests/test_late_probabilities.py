"""LateProbabilities（材料にする全頭の予想の確率）のテスト。予想モデルは動かさず、呼ばれ方を覚える偽の入口で確かめる。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from yosou.shared.feature import PredictionTiming
from yosou.shared.workflow import PROBABILITY, WIN_PROBABILITY

from 地方の直前の買い目.late_probabilities import LateProbabilities

from 地方の直前の買い目.testing.fake_predict_command import FakePredictCommand

RID = "2026113044120105"
MODELS = Path("架空のモデル")
DB = Path("架空の写し.duckdb")


def _table(win: float, top3: float) -> pd.DataFrame:
    """2頭と、馬番の無い行（外される）の予想の表。"""
    return pd.DataFrame({"馬番": ["1", "2", None], WIN_PROBABILITY: [win, win / 2, 0.0], PROBABILITY: [top3, top3 / 2, 0.0]})


def test_当日の予想は券種なしの入口_出馬表の予想はふつうの入口で出す() -> None:
    command = FakePredictCommand(with_pools=_table(0.10, 0.30), pool_free=_table(0.20, 0.50))
    table = LateProbabilities(MODELS, command).of(None, RID, DB)
    # 学習用の表の当日の予想は券種のオッズを消した DB で作ったので、通知でも券種のオッズを使わない入口で出す
    assert [(name, args.timing) for name, args in command.calls] == [
        ("pool_free_prediction", PredictionTiming.RACE_DAY), ("prediction", PredictionTiming.THURSDAY)]
    # 単勝オッズは渡さず（元DB のいちばん新しい断面を使わせる）、学んだときと同じモデルの置き場所を渡す
    assert all(args.rid == RID and args.odds is None and args.models == MODELS and args.db == DB for _, args in command.calls)
    assert table.to_dict("list") == {"horse_no": [1, 2], "win_model": [0.20, 0.10], "top3_model": [0.50, 0.25],
                                     "win_free": [0.10, 0.05], "top3_free": [0.30, 0.15]}


def test_確率の列が無ければ_時点とモデルを添えて知らせる() -> None:
    without_win = _table(0.20, 0.50).drop(columns=[WIN_PROBABILITY])
    command = FakePredictCommand(with_pools=_table(0.10, 0.30), pool_free=without_win)
    with pytest.raises(LookupError, match=f"{WIN_PROBABILITY}.*架空のモデル"):
        LateProbabilities(MODELS, command).of(None, RID, DB)


def test_単勝オッズを渡すと_当日の予想にだけ_馬番とオッズの形で渡す() -> None:
    command = FakePredictCommand(with_pools=_table(0.10, 0.30), pool_free=_table(0.20, 0.50))
    LateProbabilities(MODELS, command).of(None, RID, DB, {2: 5.5, 1: 2.4})
    by_name = {name: args for name, args in command.calls}
    # 当日の予想（買い目を決める断面のオッズで出す）にだけ渡す。出馬表の時点の予想はオッズを使わない
    assert by_name["pool_free_prediction"].odds == ["1:2.4", "2:5.5"] and by_name["prediction"].odds is None
