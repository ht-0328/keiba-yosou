"""記録の成績の表（記録の数・目的ごとの候補・そろえた確率の誤差・モデルの組ごとの判断）のテスト。買い目・着順・払戻は架空。"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import pytest

from 共通 import codes
from 地方の直前の買い目 import late_columns as c
from 地方の直前の買い目.late_bet_file import LateBetFile
from 地方の直前の買い目.late_note_data import LateNoteData
from 地方の直前の買い目.late_predictor import LatePredictor
from 地方の直前の買い目.market_scale import MarketScale
from 地方の直前の買い目.note_agreement_table import NoteAgreementTable
from 地方の直前の買い目.note_calibration_table import NoteCalibrationTable
from 地方の直前の買い目.note_candidate_table import NoteCandidateTable
from 地方の直前の買い目.note_coverage_table import NoteCoverageTable

from 地方の直前の買い目.testing.fake_models import FakeModels
from 地方の直前の買い目.testing.late_record_samples import local_db

#: 12/02 の A（勝負。組の判断が割れる）と B（見送り）、12/03 の C（材料不足）と D（勝負。組の判断がそろう。8番は着順なし）。
A, B, C, D = "2026120244120105", "2026120244120106", "2026120344120107", "2026120344120108"
_KEY = ("開催年", "開催月日", "競馬場コード", '"開催回[第N回]"', '"開催日目[N日目]"', "レース番号")
HEADS = 12
#: レース → 着順の早い順の馬番（残りの馬は、そのあとに馬番の順）。D の 8番は着順が付かない。
_ORDERS: dict[str, tuple[int, ...]] = {A: (3, 2, 8), B: (1, 2, 3), D: (2, 3, 5)}
_NO_FINISH: dict[str, tuple[int, ...]] = {D: (8,)}


def _snapshot(numbers: list[int]) -> pd.DataFrame:
    return pd.DataFrame({c.HORSE_NO: numbers, c.ODDS_NOW: [2.0 * no for no in numbers], c.ODDS_A: [2.2 * no for no in numbers],
                         c.ODDS_B: [2.4 * no for no in numbers], c.ODDS_FIRST: [1.8 * no for no in numbers],
                         c.ODDS_BACK_2: [2.1 * no for no in numbers], c.ODDS_BACK_5: [2.1 * no for no in numbers],
                         c.ODDS_BACK_35: [2.5 * no for no in numbers], c.PLACE_LOW_A: [1.2 * no for no in numbers],
                         c.PLACE_LOW: [1.1 * no for no in numbers], c.PLACE_HIGH: [1.5 * no for no in numbers], "announced": "12021530"})


def _probabilities() -> pd.DataFrame:
    """勝つ確率は 3番、3着以内の確率は 5番人気以下では 8番がいちばん高い。"""
    numbers = list(range(1, HEADS + 1))
    win = [0.30 if no == 3 else 0.06 for no in numbers]
    top3 = [0.50 if no == 8 else 0.25 for no in numbers]
    return pd.DataFrame({c.HORSE_NO: numbers, c.WIN_MODEL: win, c.TOP3_MODEL: top3, c.WIN_FREE: win, c.TOP3_FREE: top3})


def _bets(likeness: float, check_likeness: float, numbers: list[int] | None = None):
    checks = [("組甲", FakeModels({6: 0.7}, {6: 1.2})), ("組乙", FakeModels({6: check_likeness}, {6: 1.2}))]
    predictor = LatePredictor(FakeModels({6: likeness}, {6: 1.2}), MarketScale({}), checks=checks)
    return predictor.bets(A, _snapshot(numbers or list(range(1, HEADS + 1))), _probabilities())


def _folder(folder: Path) -> Path:
    file = LateBetFile()
    file.write(folder / "2026-12-02" / f"{A}.直前.json", _bets(0.65, 0.5))                 # 勝負。組乙は線の下 → 割れる
    file.write(folder / "2026-12-02" / f"{B}.直前.json", _bets(0.50, 0.5))                 # 見送り。組甲は勝負と見る
    file.write(folder / "2026-12-03" / f"{C}.直前.json", _bets(0.65, 0.7, list(range(1, HEADS))))   # 12番のオッズが無い → 材料不足
    file.write(folder / "2026-12-03" / f"{D}.直前.json", _bets(0.65, 0.7))                 # 勝負。どの組も勝負
    return folder


def _db(path: Path) -> Path:
    """払戻（A と C だけ）と、確定着順（A・B・D）の入った地方の元DB。"""
    local_db(path)
    con = duckdb.connect(str(path))
    con.execute(f"CREATE TABLE se ({', '.join(f'{name} VARCHAR' for name in (*_KEY, 'データ区分', 'データ作成年月日', '馬番', '確定着順'))})")
    for rid, first in _ORDERS.items():
        order = [*first, *(no for no in range(1, HEADS + 1) if no not in first)]
        rows = [(no, 0 if no in _NO_FINISH.get(rid, ()) else place) for place, no in enumerate(order, start=1)]
        for no, place in rows:
            con.execute("INSERT INTO se VALUES (?, ?, ?, ?, ?, ?, '7', ?, ?, ?)",
                        [rid[:4], rid[4:8], rid[8:10], rid[10:12], rid[12:14], rid[14:16], rid[:8], f"{no:02d}", f"{place:02d}"])
    con.close()
    return path


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> LateNoteData:
    root = tmp_path_factory.mktemp("notes")
    return LateNoteData.read("2026-12-01", "2026-12-31", folder=_folder(root / "買い目"), db_path=_db(root / "nv.duckdb"))


def test_記録の数は_型を決められなかった理由と_着順の無いレースも出す(data: LateNoteData) -> None:
    rows = dict(NoteCoverageTable().table(data).rows)
    assert rows["通知が書いたレース"] == 4 and rows["型を決めたレース（勝負）"] == 2 and rows["型を決めたレース（見送り）"] == 1
    assert rows["型を決められなかったレース"] == 1 and rows["　理由: 材料不足: 今の断面にオッズの無い出走馬がいる"] == 1
    assert rows["入力の記録のあるレース"] == 4 and rows["着順のあるレース"] == 3 and rows["着順のまだ無いレース"] == 1


def test_候補は_同じ条件の人気最上位と同じレースで比べる(data: LateNoteData) -> None:
    table = NoteCandidateTable().table(data)
    lines = {(row[0], row[1]): row for row in table.rows}
    winner, base = lines[("全部のレース", "勝ち候補")], lines[("全部のレース", "勝ち候補と比べる馬")]
    # 勝ち候補は 3番（A で 1着・B で 3着・D で 2着）。比べる馬は 2番（1番人気を除いた人気最上位。D で 1着）
    assert winner[2:7] == [3, 1, "33.3%", 3, "100.0%"] and base[2:5] == [3, 1, "33.3%"]
    assert winner[7] == "+0.0" and "〜" in winner[8] and winner[9] == 0
    hole, hole_base = lines[("全部のレース", "穴の入着候補")], lines[("全部のレース", "穴の入着候補と比べる馬")]
    # 穴の入着候補は 8番（A で 3着。D は着順が付かず、来なかったと数える）。比べる馬は 5番（D で 3着）
    assert hole[2:7] == [3, 0, "0.0%", 1, "33.3%"] and hole_base[5:7] == [1, "33.3%"]
    assert lines[("全部のレース", "購入軸")][2] == 3 and lines[("全部のレース", "購入軸")][7] == "—"
    assert ("荒れそうなレース（11頭以上・1〜3番人気の支持 70% 未満）", "勝ち候補") in lines


def test_そろえた確率の誤差は_全頭に着順の付いたレースだけで比べる(data: LateNoteData) -> None:
    table = NoteCalibrationTable().table(data)
    assert "取消・中止の馬がいて入れなかったレース 1" in table.note           # D は 8番に着順が無い
    lines = {(row[0], row[1]): row for row in table.rows}
    assert lines[("勝つ確率", "Brier")][2:4] == [2, 24] and lines[("3着以内の確率", "Log loss")][2:4] == [2, 24]
    # 勝つ確率の合計は 0.96 → そろえると少し上がる。差は そろえた − モデルの出した値
    brier = lines[("勝つ確率", "Brier")]
    assert float(brier[6]) == pytest.approx(float(brier[5]) - float(brier[4]), abs=1e-6)


def test_モデルの組ごとの判断は_そろったレースと割れたレースを分ける(data: LateNoteData) -> None:
    table = NoteAgreementTable().table(data)
    lines = {row[0]: row for row in table.rows}
    # 勝負は A（割れた。結果あり）と D（そろった。払戻がまだ無い）。見送りの B は、勝負と見た組がある
    assert lines["全体"][1:3] == [2, 1] and lines["全体"][3] == "—" and lines["全体"][4] == 1 and lines["全体"][5].endswith("（1レース）")
    assert lines["全体"][6:8] == [1, 1]
    assert lines["2026Q4"][1] == 2 and lines[codes.venue_name(A[8:10])][1] == 2


def test_買い目のファイルが無ければ_元DBを開かずに空(tmp_path: Path) -> None:
    empty = LateNoteData.read("2026-12-01", "2026-12-31", folder=tmp_path, db_path=tmp_path / "無い.duckdb")
    assert empty.saved == [] and empty.finishes.empty and empty.finished == set()
