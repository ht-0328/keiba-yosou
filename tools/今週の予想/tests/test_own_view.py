"""見立て（オッズを見ない予想）を読む・保存する・付ける部品のテスト。値は架空。DB は開かない。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from yosou.shared.dataset import column_names as ids
from yosou.shared.feature import PredictionTiming
from yosou.shared.workflow import PROBABILITY, WIN_PROBABILITY

from 今週の予想.own_view import own_top3_rank, own_win_order, own_win_rank
from 今週の予想.own_view_attacher import OwnViewAttacher
from 今週の予想.own_view_store import OwnViewStore

RID = "2026121306050101"


def _table(rows: dict[int, tuple[float, float]]) -> pd.DataFrame:
    """予測の表（馬番・1着の確率・3着以内の確率）。"""
    return pd.DataFrame({ids.HORSE_NO: list(rows), WIN_PROBABILITY: [win for win, _ in rows.values()],
                         PROBABILITY: [top3 for _, top3 in rows.values()]})


class _Thursday:
    """木曜の時点のモデルの予測の代わり。呼ばれた回数を数える。"""

    def __init__(self, rows: dict[int, tuple[float, float]]) -> None:
        self.rows, self.calls = rows, 0

    def __call__(self, con, race_id: str) -> pd.DataFrame:
        self.calls += 1
        return _table(self.rows)


def test_見立ては保存して読める(tmp_path: Path) -> None:
    store = OwnViewStore(tmp_path)
    assert store.read(RID) is None
    assert store.exists(RID) is False
    path = store.write(RID, {3: (0.20, 0.55), 1: (0.10, 0.30)})
    assert path == tmp_path / "2026-12-13" / "見立て" / f"{RID}.json"
    assert store.read(RID) == {1: (0.10, 0.30), 3: (0.20, 0.55)}
    assert store.exists(RID) is True


def test_木曜の時点は予想そのものを見立てにして_保存しない(tmp_path: Path) -> None:
    thursday, store = _Thursday({}), OwnViewStore(tmp_path)
    view = OwnViewAttacher(thursday, store).view(None, RID, PredictionTiming.THURSDAY, _table({1: (0.3, 0.6), 2: (0.1, 0.2)}))
    assert view == {1: (0.3, 0.6), 2: (0.1, 0.2)} and thursday.calls == 0 and store.read(RID) is None


def test_ほかの時点は_保存した見立てを読み_無ければ木曜のモデルで出して保存する(tmp_path: Path) -> None:
    thursday, store = _Thursday({1: (0.3, 0.6), 2: (0.1, 0.2), 3: (0.2, 0.4)}), OwnViewStore(tmp_path)
    attacher = OwnViewAttacher(thursday, store)
    today = _table({1: (0.5, 0.8), 2: (0.2, 0.3), 3: (0.1, 0.2)})   # 当日のモデルの確率（見立てには使わない）
    assert attacher.view(None, RID, PredictionTiming.RACE_DAY, today) == {1: (0.3, 0.6), 2: (0.1, 0.2), 3: (0.2, 0.4)}
    assert thursday.calls == 1 and store.read(RID) == {1: (0.3, 0.6), 2: (0.1, 0.2), 3: (0.2, 0.4)}
    # 2回目は保存したものを読む（木曜のモデルは動かさない）。取消で 2 が減っても、残った馬だけを返す
    assert attacher.view(None, RID, PredictionTiming.RACE_DAY, _table({1: (0.5, 0.8), 3: (0.1, 0.2)})) == {1: (0.3, 0.6), 3: (0.2, 0.4)}
    assert thursday.calls == 1
    # 保存に無い馬がいれば、出し直す
    thursday.rows = {**thursday.rows, 4: (0.05, 0.1)}
    assert 4 in attacher.view(None, RID, PredictionTiming.DAY_BEFORE, _table({1: (0.5, 0.8), 4: (0.1, 0.2)})) and thursday.calls == 2


def test_馬番の無い予想と_1着のモデルの無い予想には見立てを付けない(tmp_path: Path) -> None:
    thursday = _Thursday({1: (0.3, 0.6)})
    attacher = OwnViewAttacher(thursday, OwnViewStore(tmp_path))
    assert attacher.view(None, RID, PredictionTiming.RACE_DAY, pd.DataFrame({ids.HORSE_NO: [None], PROBABILITY: [0.5]})) == {}
    assert attacher.view(None, RID, PredictionTiming.THURSDAY, pd.DataFrame({ids.HORSE_NO: [1], PROBABILITY: [0.5]})) == {}


def test_予想の_JSON_から見立ての順を読む() -> None:
    forecast = {"horses": [{"horse_no": 3, "own_win_probability": 0.2, "own_probability": 0.4},
                           {"horse_no": 1, "own_win_probability": 0.3, "own_probability": 0.35},
                           {"horse_no": 2, "own_win_probability": 0.2, "own_probability": 0.6}]}
    assert own_win_order(forecast) == [1, 2, 3]   # 同じ確率は馬番の小さい順
    assert own_win_rank(forecast) == {1: 1, 2: 2, 3: 3} and own_top3_rank(forecast) == {2: 1, 3: 2, 1: 3}
    # 1頭でも見立ての無い馬がいれば（見立てのモデルが入る前の版）、空
    assert own_win_order({"horses": [{"horse_no": 1, "own_win_probability": None}, {"horse_no": 2, "own_win_probability": 0.1}]}) == []
