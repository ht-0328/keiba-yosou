"""LateField（馬の顔ぶれの突き合わせ）と、顔ぶれがそろわないレースを正常に扱わないことのテスト。値は架空。

合成の例: 同じ分に2回の更新・1頭の欠け・取消・同じオッズの1番人気・4頭と5頭・1〜3番人気の支持がちょうど 70%。"""

from __future__ import annotations

import duckdb
import pandas as pd

from 地方の直前の買い目 import late_columns as c
from 地方の直前の買い目.late_bets import BATTLE, SKIP, UNDECIDED, LateBets
from 地方の直前の買い目.late_field import LateField
from 地方の直前の買い目.late_flow import LateFlow
from 地方の直前の買い目.late_predictor import LatePredictor
from 地方の直前の買い目.late_rule import LateRule
from 地方の直前の買い目.market_scale import MarketScale
from 地方の直前の買い目.repository import OddsSnapshotRepository

from 地方の直前の買い目.testing.fake_models import FakeModels
from 地方の直前の買い目.testing.late_race import race

RID = "2026111844120105"
_KEY = ("開催年", "開催月日", "競馬場コード", '"開催回[第N回]"', '"開催日目[N日目]"', "レース番号")
_KEY_VALUES = ("2026", "1118", "44", "12", "01", "05")


def _snapshot(numbers: list[int], odds: dict[int, float] | None = None) -> pd.DataFrame:
    odds = odds or {}
    return pd.DataFrame({c.HORSE_NO: numbers, c.ODDS_NOW: [odds.get(no, 2.0 * no) for no in numbers], c.ODDS_A: [2.2 * no for no in numbers],
                         c.ODDS_B: [2.4 * no for no in numbers], c.ODDS_FIRST: [1.8 * no for no in numbers],
                         c.ODDS_BACK_2: [2.1 * no for no in numbers], c.ODDS_BACK_5: [2.1 * no for no in numbers],
                         c.ODDS_BACK_35: [2.5 * no for no in numbers], c.PLACE_LOW_A: [1.2 * no for no in numbers],
                         c.PLACE_LOW: [1.1 * no for no in numbers], c.PLACE_HIGH: [1.5 * no for no in numbers], "announced": "11181530",
                         "now_values": 1})


def _probabilities(numbers: list[int]) -> pd.DataFrame:
    heads = len(numbers)
    return pd.DataFrame({c.HORSE_NO: numbers, c.WIN_MODEL: [1 / heads] * heads, c.TOP3_MODEL: [3 / heads] * heads,
                         c.WIN_FREE: [1 / heads] * heads, c.TOP3_FREE: [3 / heads] * heads})


def _predictor() -> LatePredictor:
    return LatePredictor(FakeModels({6: 0.65}, {6: 1.2}), MarketScale({}))


def _twice_in_a_minute() -> duckdb.DuckDBPyConnection:
    """15:30 の断面に、1番のオッズが2つ（2.4 倍と 2.6 倍）ある時系列オッズ。2番は1つだけ。"""
    con = duckdb.connect()
    for table, columns in (("o1", ("データ区分", "発表月日時分")), ("o1__単勝オッズ", ("発表月日時分", "馬番", "オッズ")),
                           ("o1__複勝オッズ", ("発表月日時分", "馬番", "最低オッズ", "最高オッズ"))):
        con.execute(f'CREATE TABLE "{table}" ({", ".join(f"{name} VARCHAR" for name in (*_KEY, *columns))})')
    con.execute("INSERT INTO o1 VALUES (?, ?, ?, ?, ?, ?, '1', '11181530')", list(_KEY_VALUES))
    for horse, odds in (("01", "0024"), ("01", "0026"), ("02", "0050")):
        con.execute('INSERT INTO "o1__単勝オッズ" VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)', [*_KEY_VALUES, "11181530", horse, odds])
    return con


def test_同じ分に2回更新された馬は_読むたびに同じ値で_違うオッズの数が分かる() -> None:
    frames = [OddsSnapshotRepository(_twice_in_a_minute()).load(RID).set_index("horse_no") for _ in range(3)]
    assert {frame.loc[1, "odds_now"] for frame in frames} == {2.6}           # どちらが新しいか分からないので、決まった側（大きいほう）を返す
    assert frames[0]["now_values"].to_dict() == {1: 2, 2: 1}                 # 1番は違うオッズが2つ


def test_同じ時刻に違うオッズのある馬がいるレースは_材料不足で型を決めない() -> None:
    snapshot = _snapshot(list(range(1, 13)))
    snapshot.loc[snapshot[c.HORSE_NO] == 3, "now_values"] = 2
    bets = _predictor().bets(RID, snapshot, _probabilities(list(range(1, 13))))
    assert bets.kind == UNDECIDED and bets.reason == "材料不足: 同じ時刻に違うオッズが2つある馬がいる（3番）" and bets.marks is None
    assert bets.notes.inputs["顔ぶれ"]["同じ時刻に違うオッズのある馬番"] == [3] and bets.notes.candidates is None


def test_オッズの無い出走馬が1頭いるレースは_材料不足で型を決めない() -> None:
    # 予想は 1〜12番がいる前提で出ているが、今の断面に 9番のオッズが無い（発売のあとの取消が元DB に届いていない・断面が欠けた）
    numbers = [no for no in range(1, 13) if no != 9]
    bets = _predictor().bets(RID, _snapshot(numbers), _probabilities(list(range(1, 13))))
    assert bets.kind == UNDECIDED and bets.reason == "材料不足: 今の断面にオッズの無い出走馬がいる（9番）"
    assert bets.notes.inputs["顔ぶれ"] == {"馬番": numbers, "取消として除いた馬番": [], "オッズの無い出走馬": [9],
                                         "同じ時刻に違うオッズのある馬番": [], "2回ある馬番": []}
    assert LateBets.from_dict(bets.to_dict()) == bets                       # 材料不足の記録も、書いて読み直せる


def test_出走馬にいない馬のオッズは_取消として除いて_そのまま進める() -> None:
    # 元DB は 12番の取消を知っている（予想に 12番がいない）が、断面には 12番のオッズが残っている
    bets = _predictor().bets(RID, _snapshot(list(range(1, 13))), _probabilities(list(range(1, 12))))
    assert bets.kind == BATTLE and bets.picks[0].horse_no == 6
    assert bets.notes.inputs["顔ぶれ"]["取消として除いた馬番"] == [12] and bets.notes.inputs["頭数"] == 11
    assert [horse["馬番"] for horse in bets.notes.inputs["馬"]] == list(range(1, 12))     # 人気も支持も、残った 11頭のオッズから


def test_顔ぶれは_断面と出走馬の両方にいる馬() -> None:
    field = LateField.of(_snapshot([1, 2, 3, 4, 5, 6, 7, 8]), [1, 2, 3, 4, 5, 6, 7, 9])
    assert field.horses == (1, 2, 3, 4, 5, 6, 7) and field.scratched == (8,) and field.without_odds == (9,)
    assert field.problem == "材料不足: 今の断面にオッズの無い出走馬がいる（9番）"
    assert LateField.of(_snapshot([1, 2, 3]), [1, 2, 3]).problem == ""
    doubled = pd.concat([_snapshot([1, 2, 3]), _snapshot([2])], ignore_index=True)
    assert LateField.of(doubled, [1, 2, 3]).problem == "材料不足: 断面に同じ馬番が2回ある（2番）"


def test_4頭は型を決めず_5頭は決める() -> None:
    four = _predictor().bets(RID, _snapshot([1, 2, 3, 4]), _probabilities([1, 2, 3, 4]))
    assert four.kind == UNDECIDED and "4 頭（5 頭未満）" in four.reason and four.notes.inputs["頭数"] == 4
    five = _predictor().bets(RID, _snapshot([1, 2, 3, 4, 5]), _probabilities([1, 2, 3, 4, 5]))
    assert five.kind == SKIP and five.marks is not None and five.notes.inputs["頭数"] == 5


def test_同じオッズの1番人気が2頭いれば_どちらも軸にしない() -> None:
    tied = race({1: 0.9, 2: 0.9, 5: 0.7}, {1: 1.5, 2: 1.5, 5: 1.2})
    tied.loc[tied[c.HORSE_NO] == 2, c.ODDS_NOW] = 2.0                         # 1番と 2番が同じ 2.0 倍
    flow = LateFlow()
    ranked, _, head = flow.parts(tied)
    assert ranked.loc[ranked[c.HORSE_NO].isin([1, 2]), c.POPULARITY].tolist() == [1.0, 1.0]
    assert int(head[c.HORSE_NO]) == 5                                        # 買う馬らしさは 1番と 2番が高いが、どちらも 1番人気
    again = flow.parts(tied.iloc[::-1].reset_index(drop=True))[2]            # 行の順を逆にしても同じ軸
    assert int(again[c.HORSE_NO]) == 5


def test_1から3番人気の支持がちょうど70パーセントのレースは_見送り() -> None:
    head = pd.Series({c.HORSE_NO: 5, c.LIKENESS: 0.7, c.PAYBACK: 1.2, c.ODDS_NOW: 9.0})
    rule = LateRule()
    assert not rule.battle(head, 12, 0.70) and rule.battle(head, 12, 0.6999)
    assert rule.skip_reason(head, 12, 0.70) == "1〜3番人気の支持 70.0%（70% 未満で買う）"
