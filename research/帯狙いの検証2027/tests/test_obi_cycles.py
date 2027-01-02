"""研究「帯狙いの検証2027」の続きの仮説の部品（cycles）のテスト。架空の値だけを使い、DB と保存した表は使わない。"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from 帯狙いの検証2027.analysis.combo_year import ComboYear
from 帯狙いの検証2027.cycles.catboost_residual_trainer import CatBoostResidualTrainer
from 帯狙いの検証2027.cycles.combo_parts import between, take_races, winner_log, without
from 帯狙いの検証2027.cycles.conditional_logit import ConditionalLogit
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval, day_ratio_interval
from 帯狙いの検証2027.cycles.harville_top3 import harville_top3
from 帯狙いの検証2027.cycles.race_day_table import complete_races
from 帯狙いの検証2027.cycles.residual_trainer import ResidualTrainer, as_categories, logit, stopping_point


def _combos() -> ComboYear:
    """2レース（3組と2組）。当たりは、1つ目のレースの2番目の組と、2つ目のレースの1番目の組。"""
    rows = 5
    return ComboYear(
        2026, np.array([202601010101, 202601020101]), np.array([0, 3, 5]), np.array(["2026-01-01", "2026-01-02"], dtype="datetime64[D]"),
        np.array([2.0, 4.0, 8.0, 3.0, 3.0]), np.array([0.0, 400.0, 0.0, 300.0, 0.0]), np.array([0.5, 0.3, 0.2, 0.5, 0.5]),
        np.full(rows, 0.5), np.array([0.1, 0.2, 0.3, 0.4, 0.5]), np.zeros((rows, 3), dtype=np.uint8), np.zeros((rows, 3), dtype=np.uint8),
        np.zeros((rows, 3), dtype=np.uint8))


def test_当たった組の対数の確率は_レースごとに1つ出る() -> None:
    combos = _combos()
    result = winner_log(combos, combos.q.astype(np.float64))
    assert result == pytest.approx([np.log(0.3), np.log(0.5)])


def test_当たりの組が無いレースの対数の確率は_数えない値になる() -> None:
    combos = _combos()
    empty = ComboYear(combos.year, combos.rids, combos.starts, combos.dates, combos.odds, np.array([0.0, 400.0, 0.0, 0.0, 0.0]), combos.q, combos.hv,
                      combos.lr, combos.h, combos.m, combos.pop)
    assert np.isnan(winner_log(empty, empty.q.astype(np.float64))[1])


def test_レースを取り出すと_その組だけの表になる() -> None:
    part = take_races(_combos(), np.array([1]))
    assert part.race_count == 1 and part.starts.tolist() == [0, 2] and part.payout.tolist() == [300.0, 0.0]


def test_開催日の範囲でレースの番号を選ぶ() -> None:
    assert between(_combos(), "2026-01-02", "2026-01-31").tolist() == [1]


def test_材料を効かなくすると_対数が0になる値に差し替わる() -> None:
    neutral = without(_combos(), "hv", "lr")
    assert np.log(neutral.hv).tolist() == [0.0] * 5 and neutral.lr.tolist() == [0.0] * 5


def test_条件付きロジットは_効く材料に正の重みを付け_確率はレースで合計1になる() -> None:
    rng = np.random.default_rng(7)
    races, size = 400, 6
    signal = rng.normal(size=races * size)
    noise = rng.normal(size=races * size)
    starts = np.arange(0, races * size, size)
    winners = np.zeros(races * size, dtype=bool)
    for start in starts:
        chance = np.exp(1.5 * signal[start:start + size])
        winners[start + rng.choice(size, p=chance / chance.sum())] = True
    features = np.column_stack([signal, noise])
    weights = ConditionalLogit().fit(features, winners, starts)
    probability = ConditionalLogit.probability(features, weights, starts)
    assert weights[0] == pytest.approx(1.5, abs=0.3) and abs(weights[1]) < 0.3
    assert np.add.reduceat(probability, starts) == pytest.approx(np.ones(races))


def test_引き直しの平均は_はっきり正の値なら片側のpが小さい() -> None:
    days = np.repeat(np.arange(20), 5)
    positive = day_mean_interval(np.full(100, 0.5) + np.tile([0.1, -0.1, 0.0, 0.05, -0.05], 20), days)
    assert positive["平均"] == pytest.approx(0.5) and positive["90%の幅（下）"] > 0 and positive["片側のp"] <= 0.001
    mixed = day_mean_interval(np.tile([1.0, -1.0], 50), np.arange(100))
    assert mixed["90%の幅（下）"] < 0 < mixed["90%の幅（上）"]


def test_引き直しの比は_合計どうしの比になる() -> None:
    result = day_ratio_interval(np.array([0.0, 300.0, 0.0, 100.0]), np.full(4, 100.0), np.array([1, 1, 2, 2]))
    assert result["比"] == pytest.approx(1.0) and result["90%の幅（下）"] <= 1.0 <= result["90%の幅（上）"]


def test_Harvilleの3着以内の確率は_総当たりの計算と同じになる() -> None:
    win = np.array([0.4, 0.25, 0.15, 0.12, 0.08])
    brute = np.zeros(5)
    for first, second, third in itertools.permutations(range(5), 3):
        brute[[first, second, third]] += win[first] * win[second] / (1 - win[first]) * win[third] / (1 - win[first] - win[second])
    assert harville_top3(win) == pytest.approx(brute)
    assert harville_top3(win).sum() == pytest.approx(3.0)


def test_そろったレースだけを残す_勝ち馬が1頭でないレースは除く() -> None:
    frame = pd.DataFrame({
        "race_id": ["a", "a", "b", "b", "c", "c"], "date": np.array(["2026-01-02"] * 2 + ["2026-01-01"] * 4, dtype="datetime64[D]"), "no": [2, 1, 1, 2, 1, 2],
        "won": [True, False, False, False, True, False], "q_final": [0.6, 0.4, 0.5, 0.5, np.nan, 0.5],
    })
    kept = complete_races(frame, ["q_final"])
    assert kept["race_id"].tolist() == ["a", "a"] and kept["no"].tolist() == [1, 2]


def test_logitは_確率の端を切って有限の値にする() -> None:
    values = logit(np.array([0.0, 0.5, 1.0]))
    assert values[1] == pytest.approx(0.0) and np.isfinite(values).all() and values[0] == pytest.approx(-values[2])


def test_読み違いを学ぶモデルは_市場が見ていない材料を拾う() -> None:
    rng = np.random.default_rng(11)
    rows = 6000
    hidden = rng.normal(size=rows)
    market = np.full(rows, 0.3)
    label = rng.random(rows) < 1.0 / (1.0 + np.exp(-(logit(market) + 1.0 * hidden)))
    features = as_categories(pd.DataFrame({"効く材料": hidden, "効かない材料": rng.normal(size=rows), "種類": rng.choice(["x", "y"], size=rows)}))
    train, valid, test = np.arange(rows) < 4000, (np.arange(rows) >= 4000) & (np.arange(rows) < 5000), np.arange(rows) >= 5000
    multiplier, rounds = ResidualTrainer().fit_predict(features, label, logit(market), train, valid, test)
    assert rounds >= 1 and np.corrcoef(multiplier, hidden[test])[0, 1] > 0.8


def _hidden_signal() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """市場（勝率 0.3 で一定）が見ていない材料で勝ち負けが決まる架空の表。返すのは 材料・勝ち負け・出発点・効く材料・（学習, 止めどき, 当てる）の行。"""
    rng = np.random.default_rng(11)
    rows = 6000
    hidden = rng.normal(size=rows)
    market = np.full(rows, 0.3)
    label = rng.random(rows) < 1.0 / (1.0 + np.exp(-(logit(market) + 1.0 * hidden)))
    features = as_categories(pd.DataFrame({"効く材料": hidden, "効かない材料": rng.normal(size=rows), "種類": rng.choice(["x", "y"], size=rows)}))
    index = np.arange(rows)
    return features, label, logit(market), hidden, (index < 4000, (index >= 4000) & (index < 5000), index >= 5000)


def test_止めどきは_いちばん良い損失が待ちの本数のあいだ更新されなければ決まる() -> None:
    assert stopping_point(np.array([5.0, 4.0, 3.0, 3.5, 3.2, 3.1, 2.0]), patience=3) == 3
    assert stopping_point(np.array([5.0, 4.0, 3.0, 3.5, 2.9, 3.1, 3.0]), patience=3) == 5
    assert stopping_point(np.array([5.0, 4.0, 3.0]), patience=3) == 3


def test_止めずに学んで止めどきを当て直すと_途中で止めた学び方と同じ値になる() -> None:
    features, label, start, _, (train, valid, test) = _hidden_signal()
    stopped, rounds = ResidualTrainer().fit_predict(features, label, start, train, valid, test)
    model, losses = ResidualTrainer(rounds=rounds + 150).fit_curve(features, label, start, train, valid)
    assert stopping_point(losses) == rounds
    assert model.predict(features[test], raw_score=True, num_iteration=rounds) == pytest.approx(stopped)


def test_別のライブラリの読み違いを学ぶモデルも_出発点を除いた分だけを返す() -> None:
    features, label, start, hidden, (train, valid, test) = _hidden_signal()
    multiplier, rounds = CatBoostResidualTrainer().fit_predict(features, label, start, train, valid, test)
    assert rounds >= 1 and np.corrcoef(multiplier, hidden[test])[0, 1] > 0.8
    # 出発点（logit(0.3) = −0.85）が足されていれば、平均は大きく負になる。
    assert abs(float(multiplier.mean())) < 0.3


def test_レースごとに合計1にそろえる() -> None:
    from 帯狙いの検証2027.cycles.board_buying import normalized

    assert normalized(np.array([1.0, 3.0, 2.0, 2.0]), np.array([0, 2, 4])) == pytest.approx([0.25, 0.75, 0.5, 0.5])


def test_予算に入らない組は飛ばして_次の組を積む() -> None:
    from 帯狙いの検証2027.cycles.board_buying import fill_budget

    stake = np.array([6000.0, 5000.0, 4000.0, 100.0])
    assert fill_budget(np.array([0, 1, 2, 3]), stake).tolist() == [0, 2]


def test_点数の高い順に買って_帯に届く組の見込みだけを帯の見込みに数える() -> None:
    from 帯狙いの検証2027.cycles.board_buying import settle_races

    combos = _combos()
    stake = np.array([5000.0, 5000.0, 5000.0, 5000.0, 20000.0])
    final = np.array([100.0, 200.0, 300.0, 250.0, 300.0])
    chance = np.array([0.5, 0.3, 0.2, 0.6, 0.4])
    table = settle_races(combos, final, np.array([1.0, 3.0, 2.0, 1.0, 9.0]), stake, np.ones(5, dtype=bool), {"市場": chance})
    first, second = table.iloc[0], table.iloc[1]
    # 1つ目のレース: 点数の高い 2番目・3番目の組を 5,000円ずつ。帯に届くのは 5,000円 × 200倍 と 5,000円 × 300倍 の両方。
    assert first["picked"].tolist() == [1, 2] and first["投資"] == 10000 and first["帯の見込み（市場）"] == pytest.approx(0.5)
    assert first["払戻"] == pytest.approx(5000 * 400 / 100) and not first["帯"] and first["的中"]
    # 2つ目のレース: 2万円の組は上限を超えるので買えない。残りの組は当たりで、5,000円 × 250倍 は帯に届く。
    assert second["picked"].tolist() == [3] and second["帯の見込み（市場）"] == pytest.approx(0.6) and second["見込みの払戻（市場）"] == pytest.approx(0.6 * 250 * 5000)
