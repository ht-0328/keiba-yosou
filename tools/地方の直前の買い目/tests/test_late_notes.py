"""買い目と一緒に残す記録（そろえた確率・目的ごとの候補・モデルの組ごとの判断）のテスト。値は架空。"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from 地方の直前の買い目 import late_columns as c
from 地方の直前の買い目.calibration_check import ORDER_CHECK, TOTAL_CHECK, WIN_WITHIN_TOP3_CHECK, CalibrationCheck
from 地方の直前の買い目.late_bets import BATTLE, SKIP, LateBets
from 地方の直前の買い目.late_candidates import AXIS, HOLE, HOLE_BASE, WINNER, WINNER_BASE, LateCandidates
from 地方の直前の買い目.late_field import LateField
from 地方の直前の買い目.late_flow import LateFlow
from 地方の直前の買い目.late_input_rows import LateInputRows
from 地方の直前の買い目.late_model_store import LateModelStore
from 地方の直前の買い目.late_predictor import LatePredictor
from 地方の直前の買い目.late_seed_judgments import LateSeedJudgments
from 地方の直前の買い目.market_scale import MarketScale
from 地方の直前の買い目.race_calibration import RaceCalibration

from 地方の直前の買い目.testing.fake_models import FakeModels
from 地方の直前の買い目.testing.late_race import race


def test_勝つ確率は合計で割って1に_3着以内の確率は同じ値を足して3にそろえる() -> None:
    calibration = RaceCalibration()
    win = calibration.win(pd.Series([0.5, 0.3, 0.4]))
    assert [round(value, 4) for value in win] == [0.4167, 0.25, 0.3333] and round(win.sum(), 9) == 1.0
    raw = pd.Series([0.9, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1])                 # 合計 3.7
    top3 = calibration.top3(raw)
    assert round(top3.sum(), 6) == 3.0 and (top3 < raw).all() and top3.between(0, 1).all()
    assert top3.rank().tolist() == raw.rank().tolist()                       # 順は変わらない
    low = calibration.top3(pd.Series([0.2, 0.2, 0.1, 0.1, 0.1]))             # 合計 0.7 → 上げて 3 に
    assert round(low.sum(), 6) == 3.0 and low[0] == low[1]
    assert calibration.top3(pd.Series([0.4, 0.3, 0.2])).tolist() == [1.0, 1.0, 1.0]   # 3頭以下は全部 3着以内


def test_そろえた確率の確かめは_外れたものの名前を返す() -> None:
    check, calibration = CalibrationCheck(), RaceCalibration()
    raw_win, raw_top3 = pd.Series([0.4, 0.3, 0.2, 0.1, 0.05]), pd.Series([0.8, 0.7, 0.6, 0.4, 0.2])
    win, top3 = calibration.win(raw_win), calibration.top3(raw_top3)
    assert check.failed(raw_win, raw_top3, win, top3) == []
    assert check.failed(raw_win, raw_top3, raw_win, top3) == [TOTAL_CHECK]                   # 合計が 1.05 のまま
    assert check.failed(raw_win, raw_top3, win[::-1].reset_index(drop=True), top3) == [WIN_WITHIN_TOP3_CHECK, ORDER_CHECK]


def test_入力の記録は_馬ごとのオッズと人気と_そろえる前と後の確率() -> None:
    flow = LateFlow()
    ranked, _, _ = flow.parts(race({5: 0.7}, {5: 1.2}))
    record = LateInputRows().of(ranked, LateField(tuple(range(1, 13))), "12161530")
    assert record["オッズの発表月日時分"] == "12161530" and record["頭数"] == 12 and record["顔ぶれ"]["馬番"] == list(range(1, 13))
    first = record["馬"][0]
    assert (first["馬番"], first["単勝オッズ"], first["人気"], first["勝つ確率"], first["3着以内の確率"]) == (1, 2.0, 1, 0.25, 0.4)
    assert round(sum(horse["そろえた勝つ確率"] for horse in record["馬"]), 3) == 1.0
    assert round(sum(horse["そろえた3着以内の確率"] for horse in record["馬"]), 3) == 3.0
    assert first["買う馬らしさ"] == 0.1 and first["見立ての順位"] == 6
    assert "モデル" not in record                                                          # モデルを見分ける情報を渡さなければ、項目ごと出さない
    named = LateInputRows(model={"学んだ日": "2026-12-01"})
    assert named.of(ranked, LateField(tuple(range(1, 13))), "12161530")["モデル"] == {"学んだ日": "2026-12-01"}
    assert named.short(LateField((1, 2)), "12161530")["モデル"] == {"学んだ日": "2026-12-01"}


def test_目的ごとの候補は_別々に選ぶ() -> None:
    flow = LateFlow()
    ranked, dangers, head = flow.parts(race({5: 0.7}, {5: 1.2}))
    found = LateCandidates().of(ranked, dangers, head)
    # 1番（1番人気で 消）を除いて、勝つ確率がいちばん高いのは 2番。比べる馬（同じ条件の人気最上位）も 2番
    assert (found[WINNER]["馬番"], found[WINNER_BASE]["馬番"]) == (2, 2) and found[WINNER]["勝つ確率"] == 0.3
    # 5番人気以下で 3着以内の確率がいちばん高いのは 5番（0.30）。比べる馬は 5番人気の 5番
    assert (found[HOLE]["馬番"], found[HOLE_BASE]["馬番"], found[HOLE]["人気"]) == (5, 5, 5)
    # 購入軸は、買う馬らしさ1位の 5番（勝ち候補とは別の馬）
    assert found[AXIS]["馬番"] == 5 and found[AXIS]["買う馬らしさ"] == 0.7 and "妙味" in found[AXIS]["理由"]
    hole = LateCandidates().of(*flow.parts(race({8: 0.7}, {8: 1.2}).assign(**{c.TOP3_MODEL: [0.4, 0.55, 0.45, 0.35, 0.2, 0.25, 0.2, 0.33, 0.1, 0.08, 0.05, 0.04]})))
    assert (hole[HOLE]["馬番"], hole[HOLE_BASE]["馬番"]) == (8, 5)                # 穴の入着候補（8番）と、人気最上位（5番）が分かれる


def test_候補の条件に合う馬がいなければ_その候補は無い() -> None:
    flow = LateFlow()
    found = LateCandidates().of(*flow.parts(race({}, {}, heads=4)))
    assert found[HOLE] is None and found[HOLE_BASE] is None and found[WINNER]["馬番"] == 2


def test_モデルの組ごとの判断は_基準と同じ型と軸ならそろった() -> None:
    flow, scale = LateFlow(), MarketScale({})
    features = race({}, {}).drop(columns=[c.LIKENESS, c.PAYBACK, c.MARKET_TOP3]).assign(**{c.RACE_ID: "2026121644120105"})
    base = flow.judge(scale.attach(FakeModels({5: 0.7}, {5: 1.2}).score(features)))
    assert base.kind == BATTLE and base.head_no == 5 and round(base.likeness_gap, 2) == 0.15 and round(base.payback_gap, 2) == 0.2
    same = LateSeedJudgments(flow, scale, [("甲", FakeModels({5: 0.6}, {5: 1.1})), ("乙", FakeModels({5: 0.8}, {5: 1.3}))]).of(features, base)
    assert same["そろった"] is True and same["勝負と見た組の数"] == 2 and same["組の数"] == 2 and same["基準"]["型"] == BATTLE
    # 線のすぐ下に出た組が1つあると、割れる（その組の見送りの理由と、線までの差が残る）
    split = LateSeedJudgments(flow, scale, [("甲", FakeModels({5: 0.6}, {5: 1.1})), ("乙", FakeModels({5: 0.54}, {5: 1.3}))]).of(features, base)
    assert split["そろった"] is False and split["勝負と見た組の数"] == 1
    assert split["組"][1] == {"名前": "乙", "軸": 5, "型": SKIP, "買う馬らしさ": 0.54, "戻りの見込み": 1.3, "買う馬らしさの線までの差": -0.01,
                             "戻りの見込みの線までの差": 0.3, "見送りの理由": "買う馬らしさ 0.54（0.55 以上で買う）"}
    # 軸が別の馬になった組も、割れる
    moved = LateSeedJudgments(flow, scale, [("丙", FakeModels({6: 0.9}, {6: 1.3}))]).of(features, base)
    assert moved["そろった"] is False and moved["組"][0]["軸"] == 6
    assert LateSeedJudgments(flow, scale).of(features, base) is None          # 比べる組が無ければ記録しない


def test_買い目は記録を足しても変わらず_書いて読み直せる() -> None:
    numbers = list(range(1, 13))
    snapshot = pd.DataFrame({c.HORSE_NO: numbers, c.ODDS_NOW: [2.0 * no for no in numbers], c.ODDS_A: [2.2 * no for no in numbers],
                             c.ODDS_B: [2.4 * no for no in numbers], c.ODDS_FIRST: [1.8 * no for no in numbers],
                             c.ODDS_BACK_2: [2.1 * no for no in numbers], c.ODDS_BACK_5: [2.1 * no for no in numbers],
                             c.ODDS_BACK_35: [2.5 * no for no in numbers], c.PLACE_LOW_A: [1.2 * no for no in numbers],
                             c.PLACE_LOW: [1.1 * no for no in numbers], c.PLACE_HIGH: [1.5 * no for no in numbers], "announced": "11181530"})
    probabilities = pd.DataFrame({c.HORSE_NO: numbers, c.WIN_MODEL: [1 / 12] * 12, c.TOP3_MODEL: [3 / 12] * 12,
                                  c.WIN_FREE: [1 / 12] * 12, c.TOP3_FREE: [3 / 12] * 12})
    models = FakeModels({6: 0.65}, {6: 1.2})
    plain = LatePredictor(models, MarketScale({})).bets("2026111844120105", snapshot, probabilities)
    checked = LatePredictor(models, MarketScale({}), checks=[("別の組", FakeModels({6: 0.5}, {6: 1.2}))]).bets("2026111844120105", snapshot, probabilities)
    assert (checked.kind, checked.picks, checked.marks, checked.reason) == (plain.kind, plain.picks, plain.marks, plain.reason)
    assert plain.notes.judgments is None and checked.notes.judgments["そろった"] is False
    assert set(checked.to_dict()) >= {"入力", "候補", "モデルの組ごとの判断", "印", "買う馬"}
    again = LateBets.from_dict(checked.to_dict())
    assert again.notes == checked.notes and again.picks == checked.picks
    old = {name: value for name, value in checked.to_dict().items() if name not in ("入力", "候補", "モデルの組ごとの判断")}
    assert LateBets.from_dict(old).notes is None                               # 前の版で書いたファイルには記録が無い


def test_別の種で学んだ組は_読めるものだけを名前の順に(tmp_path: Path) -> None:
    store = LateModelStore(tmp_path / "models")
    assert store.load_checks() == []
    (tmp_path / "models" / "別の種" / "壊れた組").mkdir(parents=True)
    assert store.load_checks() == []                                         # モデルのファイルが無い組は入れない
    assert store.check_store("種200").folder == tmp_path / "models" / "別の種" / "種200"


@pytest.mark.parametrize("heads", [5, 8, 12])
def test_そろえた確率の確かめは_架空のレースで全部通る(heads: int) -> None:
    ranked, _, _ = LateFlow().parts(race({}, {}, heads=heads))
    record = LateInputRows().of(ranked, LateField(tuple(range(1, heads + 1))), "12161530")
    assert record["そろえた確率の確かめで外れたもの"] in ([], [WIN_WITHIN_TOP3_CHECK])
