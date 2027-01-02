"""研究「帯狙いの検証2027」の部品のテスト。架空の値だけを使い、DB と保存した表は使わない。"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from 帯狙い import virtual_rules

from 帯狙いの検証2027.analysis.blend_fitter import BlendFitter, blend_probability
from 帯狙いの検証2027.analysis.blend_weights import BlendWeights
from 帯狙いの検証2027.analysis.combo_year import ComboYear
from 帯狙いの検証2027.analysis.day_budget import within_day_budget
from 帯狙いの検証2027.analysis.efficiency_picker import EfficiencyPicker
from 帯狙いの検証2027.analysis import miss_classifier as misses
from 帯狙いの検証2027.analysis.miss_classifier import MissClassifier
from 帯狙いの検証2027.analysis import notice_tickets
from 帯狙いの検証2027.analysis.notice_tickets import NoticeTickets
from 帯狙いの検証2027.analysis.obi_rules import VIRTUAL_MARGIN, VIRTUAL_MARKET_FOLLOWS, VIRTUAL_STRATEGIES, obi_stake
from 帯狙いの検証2027.analysis.position_accuracy import PositionAccuracy
from 帯狙いの検証2027.analysis.race_bets import RaceBets
from 帯狙いの検証2027.analysis.race_result import settle
from 帯狙いの検証2027.analysis.result_summary import ResultSummary
from 帯狙いの検証2027.analysis.top_combo_hits import TopComboHits
from 帯狙いの検証2027.analysis.virtual_replay import VirtualReplay
from 帯狙いの検証2027.cycles import forward_freeze

_HORSES = 5


def _year(winners: list[tuple[int, int, int]], odds: float = 500.0, payout: float = 50_000.0, boost: int | None = None) -> ComboYear:
    """5頭のレースを ``winners`` の数だけ並べた組の表（1レース 60組）。全部の組が同じオッズ。``boost`` の馬が1着の組は予想の確率を3倍にする。"""
    combos = np.array(list(itertools.permutations(range(1, _HORSES + 1), 3)), dtype=np.uint8)
    size = len(combos)
    h = np.tile(combos, (len(winners), 1))
    pay = np.zeros(len(h))
    for at, winner in enumerate(winners):
        pay[at * size + int(np.flatnonzero((combos == winner).all(axis=1))[0])] = payout
    hv = np.where(combos[:, 0] == boost, 3.0, 1.0) if boost else np.ones(size)
    hv = np.tile(hv / hv.sum(), len(winners))
    rids = 2026100406010101 + np.arange(len(winners), dtype=np.int64)
    dates = np.full(len(winners), "2026-10-04", dtype="datetime64[D]")
    return ComboYear(2026, rids, np.arange(len(winners) + 1, dtype=np.int64) * size, dates, np.full(len(h), odds), pay,
                     np.full(len(h), 1.0 / size), hv, np.zeros(len(h)), h, np.zeros_like(h), np.zeros_like(h))


def test_帯に要る金額は100円単位に切り上げ_余裕を掛けられる() -> None:
    assert obi_stake(np.array([2500.0, 3000.0, 10000.0, 0.0])).tolist() == [400.0, 400.0, 100.0, np.inf]
    assert obi_stake(np.array([500.0]), margin=1.25).tolist() == [2500.0]


def test_帯の効率の順に1レースの上限まで買い_期待値の下限とオッズの上限で絞る() -> None:
    year = _year([(1, 2, 3)], odds=500.0, boost=4)
    picked = EfficiencyPicker().pick(year, 0, year.hv)
    assert picked.stakes.tolist() == [2000.0] * 5 and (year.h[picked.rows][:, 0] == 4).all()  # 100万円 ÷ 500倍 = 2,000円を5組
    assert picked.chance == pytest.approx(float(year.hv[picked.rows].sum()))
    assert len(EfficiencyPicker(floor=30.0).pick(year, 0, year.hv).rows) == 0  # 期待値は最大でも 500 × 3/84 ≒ 17.9
    assert len(EfficiencyPicker(max_odds=500.0).pick(year, 0, year.hv).rows) == 0
    assert EfficiencyPicker(margin=1.25).pick(year, 0, year.hv).stakes.tolist() == [2500.0] * 4


def test_1日の上限はレース番号の順に当て_入らないレースを飛ばして次を見る() -> None:
    races = pd.DataFrame({"date": ["d1"] * 4 + ["d2"], "race_no": [3, 1, 2, 4, 1], "venue": [5, 5, 6, 5, 5], "cost": [9000.0, 10000.0, 6000.0, 1000.0, 10000.0]})
    kept = within_day_budget(races)
    assert kept[["date", "race_no"]].to_numpy().tolist() == [["d1", 1], ["d1", 2], ["d1", 4], ["d2", 1]]  # d1 の 3R は残り 4,000円に入らない


def test_精算は当たりの券の金額と払戻を返す() -> None:
    year = _year([(1, 2, 3)], odds=500.0, payout=60_000.0)
    winner = MissClassifier.winner(year, 0)
    result = settle(year, RaceBets(np.array([winner, winner + 1]), np.array([2000.0, 2000.0]), 0.03), year.q)
    assert (result["cost"], result["payout"], result["hit_stake"], result["hit_payout"], result["points"]) == (4000.0, 1_200_000.0, 2000.0, 1_200_000.0, 2.0)


def test_成績は帯を100円の帯と複数口の帯に分け_連敗と落ち込みを数える() -> None:
    bought = pd.DataFrame({
        "date": ["d1", "d1", "d2", "d3", "d4"], "cost": [10000.0] * 5, "payout": [0.0, 0.0, 1_200_000.0, 0.0, 2_000_000.0],
        "hit_stake": [0.0, 0.0, 2000.0, 0.0, 100.0], "hit_payout": [0.0, 0.0, 1_200_000.0, 0.0, 2_000_000.0],
        "chance": [0.02] * 5, "chance_blend": [0.01] * 5})
    row = ResultSummary().row(bought, target_races=100, years=2.0)
    assert (row["帯の回数"], row["うち100円の帯"], row["うち複数口の帯"], row["1年あたりの帯"]) == (2, 1, 1, 1.0)
    assert (row["最大の連敗"], row["いちばん深い落ち込み"], row["投資"], row["回収率"]) == (2, 20000, 50000, 64.0)
    assert row["いちばん大きい払戻を除いた収支"] == 1_150_000 and row["帯の回数の見込み（合わせた確率）"] == pytest.approx(0.05)


@pytest.mark.parametrize(("bought", "stake", "category"), [
    (None, 0.0, misses.NOT_BOUGHT),
    ([(1, 2, 3)], 2000.0, misses.OBI),
    ([(1, 2, 3)], 100.0, misses.SHORT_STAKE),
    ([(2, 1, 3), (1, 2, 4)], 2000.0, misses.WRONG_ORDER),
    ([(1, 2, 4), (3, 1, 5)], 2000.0, misses.MISSING_COMBO),
    ([(1, 2, 4), (2, 1, 5)], 2000.0, misses.MISSING_HORSE),
])
def test_取りこぼしの分類(bought: list[tuple[int, int, int]] | None, stake: float, category: str) -> None:
    year = _year([(1, 2, 3)], odds=500.0, payout=50_000.0)
    bets = None
    if bought is not None:
        rows = np.array([int(np.flatnonzero((year.h == combo).all(axis=1))[0]) for combo in bought])
        bets = RaceBets(rows, np.full(len(rows), stake))
    assert MissClassifier().classify(year, 0, bets) == category


def test_着順ごとの当たり方は_組の確率を馬ごとに足して実際の着順の馬と比べる() -> None:
    year = _year([(4, 1, 2), (1, 4, 3)], boost=4)
    races = PositionAccuracy().races(year, year.hv).set_index("着順")
    assert races.loc["1着", "rank"].tolist() == [1, 2]  # 1レース目は確率が1位の 4番が勝ち、2レース目は 4番が負けた
    assert races.loc["1着", "p"].tolist() == pytest.approx([3 / 7, 1 / 7])
    cells = PositionAccuracy().cells(year, year.hv)
    first = cells[cells["着順"] == "1着"]
    assert first["馬"].sum() == 10 and first["来た数"].sum() == 2 and first["付けた確率の合計"].sum() == pytest.approx(2.0)


def test_組の確率の上位に当たりが入ったレースを数える() -> None:
    year = _year([(4, 1, 2), (1, 4, 3)], boost=4)
    hits = TopComboHits().count(year, year.hv)
    assert hits[6] == 1 and hits[100] == 2  # 4番が1着の12組は同じ確率でいちばん高い（同点は順位を下げない）


def test_重みは当たりの組の出方から推定でき_評価する年には前の3年の平均を使う(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    year = _year([(4, int(a), int(b)) for a, b in rng.choice([1, 2, 3, 5], size=(120, 2), replace=True) if a != b] + [(1, 2, 3)] * 20, boost=4)
    weights = BlendFitter().fit(year)
    assert weights[1] > 0.5  # 予想が高く見た 4番がよく勝つので、予想の Harville の重みが大きい
    chance = blend_probability(year, weights)
    assert np.add.reduceat(chance, year.starts[:-1]) == pytest.approx(np.ones(year.race_count))
    path = tmp_path / "重み.json"
    path.write_text(json.dumps({str(y): [y - 2020, 0.0, 1.0] for y in range(2021, 2025)}), encoding="utf-8")
    saved = BlendWeights(path)
    assert saved.first_year() == 2024 and saved.for_year(2025).tolist() == pytest.approx([3.0, 0.0, 1.0])


def test_発走前の期間に仮想運用の決まりを当てると_線に届いたレースだけを1日の上限まで買う() -> None:
    year = _year([(4, 1, 2), (1, 4, 3), (4, 2, 1)], odds=500.0, payout=45_000.0, boost=4)
    table = VirtualReplay().table(year, year.hv).set_index("買い方")
    # 余裕 1.25 なので 1組 2,500円を4組（1万円）。1日 2万円なので 3レースのうち2レースだけを買う。
    assert table.loc["予", "買ったレース"] == 2 and table.loc["予", "投資"] == 20000
    assert table.loc["予", "帯の回数"] == 1 and table.loc["予", "払戻"] == 1_125_000  # 1レース目は当たり（450倍 × 2,500円）、2レース目は外れ
    assert table.loc["市", "買ったレース"] == table.loc["合", "買ったレース"]


def test_仮想運用の道具の決まりは_研究で決めた値と同じ() -> None:
    assert virtual_rules.MARGIN == VIRTUAL_MARGIN
    tool = {strategy.name: strategy for strategy in virtual_rules.STRATEGIES}
    names = {"市": virtual_rules.MARKET, "予": virtual_rules.MODEL, "合": virtual_rules.BLEND}
    for name, (source, floor, max_odds, line) in VIRTUAL_STRATEGIES.items():
        assert (tool[name].source, tool[name].floor, tool[name].max_odds) == (names[source], floor, max_odds)
        assert tool[name].line == pytest.approx(line / VIRTUAL_MARGIN)
    assert tool["市"].follows == VIRTUAL_MARKET_FOLLOWS and set(tool) == {*VIRTUAL_STRATEGIES, "市", "段"}


def test_仮想運用の道具の買い方_段_は_研究が値を固定したときの決まりと同じ() -> None:
    stage = {strategy.name: strategy for strategy in virtual_rules.STRATEGIES}["段"]
    assert (stage.source, stage.floor, stage.max_odds, stage.follows) == (virtual_rules.STAGE, 0.0, forward_freeze.VIRTUAL_MAX_ODDS, None)
    assert virtual_rules.MARGIN == forward_freeze.VIRTUAL_MARGIN and stage.line is not None
    assert set(virtual_rules.STAGE_WEIGHTS) == set(forward_freeze.FREEZE_YEARS) and all(len(weights) == 4 for weights in virtual_rules.STAGE_WEIGHTS.values())


@pytest.mark.parametrize(("tickets", "category"), [
    ([], misses.NOT_BOUGHT),
    ([("030701", 2000)], misses.OBI),
    ([("030701", 100)], misses.SHORT_STAKE),
    ([("070301", 100), ("030109", 100)], misses.WRONG_ORDER),
    ([("030709", 100), ("010309", 100)], notice_tickets.MARKED_BUT_MISSING),
    ([("030709", 100), ("070309", 100)], notice_tickets.MARKED_BUT_MISSING),
])
def test_通知の買い目は3連単と印で分類し_印が1から3着を拾えたかを別に見る(tickets: list[tuple[str, int]], category: str) -> None:

    notice = {"rid": "2026122706050811", "判断": {"型": "高配当狙い", "印": {"3": "◎", "7": "注", "1": "○", "9": "－", "5": "消"}, "買い目": [
        {"券種": "単勝", "組番": "03", "金額": 1000, "区分": ""}, *[{"券種": "3連単", "組番": combo, "金額": stake, "区分": ""} for combo, stake in tickets]]}}
    row = NoticeTickets().row(notice, "030701", 60_000)
    assert row["分類"] == category and row["1〜3着の印"] == "◎注○" and row["上位3頭が全部 印の馬"] and row["帯に届きえた"] and not row["百万馬券"]
    assert row["3連単の点数"] == len(tickets) and row["投資"] == 1000 + sum(stake for _, stake in tickets)
    unmarked = NoticeTickets().row(notice, "030705", 60_000)  # 消した馬が3着
    assert not unmarked["上位3頭が全部 印の馬"]
    assert unmarked["分類"] == (misses.NOT_BOUGHT if not tickets else notice_tickets.MISSING_MARK)
