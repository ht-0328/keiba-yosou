"""LatePredictor（材料 → 型・印・直前の買い目）と LateBets・LateBetFile のテスト。モデルは偽物。"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd

from 地方の直前の買い目 import late_columns as c
from 地方の直前の買い目.late_bet_file import LateBetFile
from 地方の直前の買い目.late_bets import BATTLE, SKIP, UNDECIDED, LateBets
from 地方の直前の買い目.late_predictor import LatePredictor
from 地方の直前の買い目.market_scale import MarketScale

from 地方の直前の買い目.testing.fake_models import FakeModels

RID = "2026111844120105"


def _snapshot(heads: int = 7) -> pd.DataFrame:
    numbers = list(range(1, heads + 1))
    return pd.DataFrame({c.HORSE_NO: numbers, c.ODDS_NOW: [2.0 * no for no in numbers], c.ODDS_A: [2.2 * no for no in numbers],
                         c.ODDS_B: [2.4 * no for no in numbers], c.ODDS_FIRST: [1.8 * no for no in numbers],
                         c.ODDS_BACK_2: [2.1 * no for no in numbers], c.ODDS_BACK_5: [2.1 * no for no in numbers],
                         c.ODDS_BACK_35: [2.5 * no for no in numbers], c.PLACE_LOW_A: [1.2 * no for no in numbers],
                         c.PLACE_LOW: [1.1 * no for no in numbers], c.PLACE_HIGH: [1.5 * no for no in numbers], "announced": "11181530"})


def _probabilities(heads: int = 7) -> pd.DataFrame:
    numbers = list(range(1, heads + 1))
    return pd.DataFrame({c.HORSE_NO: numbers, c.WIN_MODEL: [1 / heads] * heads, c.TOP3_MODEL: [3 / heads] * heads,
                         c.WIN_FREE: [1 / heads] * heads, c.TOP3_FREE: [3 / heads] * heads})


def _predictor(likeness: dict[int, float], payback: dict[int, float]) -> LatePredictor:
    """物差しは折れ線なし（単勝オッズからの計算値をそのまま使う）。"""
    return LatePredictor(FakeModels(likeness, payback), MarketScale({}))


def test_勝負のレースは_軸の単勝と_その馬から組む5つの券種() -> None:
    bets = _predictor({6: 0.65}, {6: 1.2}).bets(RID, _snapshot(12), _probabilities(12))
    assert bets.kind == BATTLE and [pick.horse_no for pick in bets.picks] == [6]
    assert bets.picks[0].opponents == (1, 2, 3, 4)                     # 3着以内の確率が同じなので馬番の若い順
    assert bets.picks[0].seconds == (1,) and bets.announced == "11181530" and not bets.empty
    assert bets.lines() == ["単勝 6（決めたときの単勝 12.0倍）100円", "馬単 6 → 1（1点 100円）", "3連単 6 → 1 → 2,3,4（3点 300円）",
                            "ワイド 6 − 1（1点 100円）", "馬連 6 − 1（1点 100円）", "3連複 6 − 1 − 2,3,4（3点 300円）"]
    # 人気が無く、予想が単勝オッズからの計算値より高い馬のうち、差がいちばん大きい 12番が ☆
    assert bets.marks.marks == {6: "◎", 1: "○", 2: "▲", 3: "△", 4: "△", 12: "☆", 5: "注"}


def test_線に届かないレースは見送りで_印と理由だけ() -> None:
    bets = _predictor({6: 0.5}, {6: 1.2}).bets(RID, _snapshot(12), _probabilities(12))
    assert bets.kind == SKIP and bets.empty and "買う馬らしさ 0.50" in bets.reason and bets.announced == "11181530"
    assert bets.marks.horses("◎") == [6]                                 # 見送りのレースでも、◎ は軸の馬
    small = _predictor({6: 0.65}, {6: 1.2}).bets(RID, _snapshot(), _probabilities())
    assert small.kind == SKIP and small.reason == "7頭（11頭以上で買う）・1〜3番人気の支持 70.7%（70% 未満で買う）"


def test_線への近さは_勝負でも見送りでも付く_出せなかったレースは_None() -> None:
    bought = _predictor({6: 0.66}, {6: 1.2}).bets(RID, _snapshot(12), _probabilities(12))
    assert round(bought.closeness, 3) == 1.091                        # min(0.66 / 0.55, 1.2 / 1.0, 12 / 11, 0.70 / 支持)
    near = _predictor({6: 0.44}, {6: 1.2}).bets(RID, _snapshot(12), _probabilities(12))
    assert near.empty and round(near.closeness, 3) == 0.8             # 0.44 / 0.55
    assert LateBets.from_dict(near.to_dict()) == replace(near, closeness=0.8, share=round(near.share, 4))
    assert _predictor({}, {}).bets(RID, pd.DataFrame(), _probabilities()).closeness is None


def test_断面が無い_頭数が足りないときは_型を決められない() -> None:
    predictor = _predictor({1: 1.0}, {1: 2.0})
    none = predictor.bets(RID, pd.DataFrame(), _probabilities())
    assert "断面がまだ無い" in none.reason and none.kind == UNDECIDED and none.marks is None
    assert "5 頭未満" in predictor.bets(RID, _snapshot(4), _probabilities(4)).reason


def test_材料は今のオッズと予想のそろった馬だけ_頭数はその数() -> None:
    snapshot = _snapshot()
    snapshot.loc[0, c.ODDS_NOW] = None
    material = LatePredictor.material(RID, snapshot, _probabilities().iloc[:6])
    assert material[c.HORSE_NO].tolist() == [2, 3, 4, 5, 6] and set(material[c.FIELD_SIZE]) == {5}
    assert set(material[c.RACE_DATE]) == {"2026-11-18"} and set(c.MATERIAL_COLUMNS) <= set(material.columns)


def test_ファイルに書いて読み直せる_無ければ_None_消せる(tmp_path: Path) -> None:
    bets = _predictor({6: 0.65}, {6: 1.2}).bets(RID, _snapshot(12), _probabilities(12))
    path = tmp_path / "日" / f"{RID}.直前.json"
    file = LateBetFile()
    assert file.read(path) is None
    file.write(path, bets)
    assert file.read(path) == replace(bets, closeness=round(bets.closeness, 4), share=round(bets.share, 4))   # 線への近さと支持は小数4桁で書く。型と印も戻る
    file.write(path, LateBets.none("理由"))
    assert file.read(path).reason == "理由" and file.read(path).kind == UNDECIDED
    file.clear(path)
    assert file.read(path) is None
