"""研究「帯狙いの検証2027」の、大勝負のレースを選ぶ研究（H19〜H24）の部品のテスト。架空の値だけを使い、DB と保存した表は使わない。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from 帯狙いの検証2027.analysis.combo_year import ComboYear
from 帯狙いの検証2027.cycles.combo_scores import attach_scores
from 帯狙いの検証2027.cycles.conditional_logit import ConditionalLogit
from 帯狙いの検証2027.cycles.board_pairs import BoardPairs
from 帯狙いの検証2027.cycles.day_bootstrap import day_ratio_gap_interval, day_slope_interval
from 帯狙いの検証2027.cycles.forward_weights import forward_fit, race_starts
from 帯狙いの検証2027.cycles.h22_top_three import trio_rows
from 帯狙いの検証2027.cycles.h24b_stacked_pre_board import as_combos
from 帯狙いの検証2027.cycles.h25_tail_calibration import apply_with_tail
from 帯狙いの検証2027.cycles.h26_agreement_combos import group_rows
from 帯狙いの検証2027.cycles.race_conditions import CONDITIONS, race_conditions
from 帯狙いの検証2027.cycles.race_day_table import TABLE
from 帯狙いの検証2027.cycles.race_signals import race_table
from 帯狙いの検証2027.cycles.signal_families import FAMILIES, family_columns
from 帯狙いの検証2027.cycles.tier_table import TIERS, tier_masks


def _races(count: int, size: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """（材料, 当たり, レースの番号）。当たりは材料の大きい馬ほど出やすい。"""
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=count * size)
    race = np.repeat(np.arange(count), size)
    chance = np.exp(signal).reshape(count, size)
    winners = np.array([rng.choice(size, p=row / row.sum()) for row in chance])
    won = np.zeros(count * size, dtype=bool)
    won[np.arange(count) * size + winners] = True
    return signal, won, race


def test_系統ごとの列は_基本の列を全部の系統に入れ_残りを1つの系統だけに入れる() -> None:
    names = ["競馬場", "出走頭数", "騎手", "指数_前走", "展開の不利_前走", "坂路_直前1F", "展開の予想_先頭の確率", "前走の着順", "調教師_勝率"]
    columns = family_columns(names)
    assert tuple(columns) == FAMILIES
    assert all(values[:2] == ["競馬場", "出走頭数"] for values in columns.values())
    assert columns["指数"][2:] == ["指数_前走"] and columns["近走"][2:] == ["展開の不利_前走", "前走の着順"]
    assert columns["人血統"][2:] == ["騎手", "調教師_勝率"] and columns["調教"][2:] == ["坂路_直前1F"] and columns["展開"][2:] == ["展開の予想_先頭の確率"]


def test_重みごとの罰を掛けると_罰を掛けた重みだけが0に寄る() -> None:
    signal, won, race = _races(300, 5, seed=3)
    features = np.column_stack([signal, signal * 0.5 + np.random.default_rng(4).normal(size=len(signal))])
    starts = race_starts(race)
    free = ConditionalLogit().fit(features, won, starts)
    held = ConditionalLogit(np.array([0.0, 50.0])).fit(features, won, starts)
    assert abs(held[1]) < abs(free[1]) * 0.2 and held[0] > 0.5


def test_年ごとの重み決めは_前の年だけで決め_当てる年の確率はレースで合計1になる() -> None:
    signal, won, race = _races(600, 4, seed=11)
    years = np.repeat(np.repeat([2020, 2021, 2022], 200), 4)
    features = np.column_stack([np.zeros(len(signal)), signal])
    result = forward_fit(features, won, race, years, (2021, 2022))
    assert np.isnan(result.probability[years == 2020]).all()
    totals = pd.Series(result.probability[years >= 2021]).groupby(race[years >= 2021]).sum()
    assert totals.to_numpy() == pytest.approx(1.0)
    assert set(result.weights) == {2021, 2022} and result.weights[2022][1] > 0.5
    assert result.extra[years == 2022] == pytest.approx(signal[years == 2022] * result.weights[2022][1])


def test_傾きの引き直しは_はっきりした傾きなら片側のpが小さい() -> None:
    rng = np.random.default_rng(5)
    x = rng.normal(size=2000)
    days = np.repeat(np.arange(100), 20)
    result = day_slope_interval(x, 2.0 * x + rng.normal(size=2000), days)
    assert result["傾き"] == pytest.approx(2.0, abs=0.1) and result["90%の幅（下）"] > 1.8 and result["片側のp"] <= 0.001


def test_絞りの段は_点数の高い順に決めた割合だけ残す() -> None:
    score = np.arange(200, dtype=float)
    masks = tier_masks(score, np.full(200, 2026))
    assert set(masks) == set(TIERS) and masks[1.0].all()
    assert masks[0.1].sum() == 20 and score[masks[0.1]].min() == 180.0 and masks[0.01].sum() == 2


def test_レースの表は_見込みの上積みと_勝ち馬の実際の上積みを出す() -> None:
    frame = pd.DataFrame({"race_id": ["a", "a", "b", "b"], "date": pd.to_datetime(["2026-01-01"] * 2 + ["2026-01-02"] * 2), "year": 2026,
                          "won": [True, False, False, True], "q_final": [0.5, 0.5, 0.8, 0.2]})
    probability = np.array([0.6, 0.4, np.nan, np.nan])
    table = race_table(frame, probability)
    assert table["race_id"].tolist() == ["a"]
    assert table["実際"].iloc[0] == pytest.approx(np.log(0.6 / 0.5))
    assert table["見込み"].iloc[0] == pytest.approx(0.6 * np.log(0.6 / 0.5) + 0.4 * np.log(0.4 / 0.5))


def _trio_combos() -> ComboYear:
    """1レース。馬 1・2・3 の6通りの組と、馬 4 を含む2組。当たりは 2-1-3。"""
    horses = np.array([[1, 2, 3], [1, 3, 2], [2, 1, 3], [2, 3, 1], [3, 1, 2], [3, 2, 1], [1, 2, 4], [4, 1, 2]], dtype=np.uint8)
    rows = len(horses)
    payout = np.zeros(rows)
    payout[2] = 900.0
    return ComboYear(2026, np.array([202601010101]), np.array([0, rows]), np.array(["2026-01-01"], dtype="datetime64[D]"),
                     np.array([5.0, 6.0, 9.0, 12.0, 150.0, 20.0, 8.0, 30.0]), payout, np.full(rows, 1.0 / rows), np.full(rows, 0.5), np.zeros(rows), horses,
                     np.zeros((rows, 3), dtype=np.uint8), np.zeros((rows, 3), dtype=np.uint8))


def test_3頭の組の確率は_6通りの並びの合計で_当たった3頭と比べる() -> None:
    combos = _trio_combos()
    probability = np.array([0.2, 0.1, 0.1, 0.1, 0.05, 0.05, 0.3, 0.1])
    row = trio_rows(combos, probability).iloc[0]
    assert row["P3"] == pytest.approx(0.6) and bool(row["決まった"]) and bool(row["帯に届く組がある"])
    assert row["市場のP3"] == pytest.approx(6 / 8) and bool(row["同じ3頭"])


def test_点数を組にそろえると_点数の欠けたレースは除かれる() -> None:
    combos = _trio_combos()
    scores = pd.DataFrame({"race_id": ["202601010101"] * 4, "no": [1, 2, 3, 4], "点": [0.1, 0.2, 0.3, 0.4]})
    kept, logs = attach_scores(combos, scores, ["点"])
    assert kept.race_count == 1 and logs["点"][0].tolist() == pytest.approx([0.1, 0.2, 0.3]) and logs["点"][7].tolist() == pytest.approx([0.4, 0.1, 0.2])
    missing, _ = attach_scores(combos, scores[scores["no"] != 4], ["点"])
    assert missing.race_count == 0


def test_レースの条件は_同じレースの馬に同じ値を付ける(tmp_path) -> None:
    (tmp_path / TABLE).mkdir(parents=True)
    pd.DataFrame({"出走頭数": [14.0, 14.0, 10.0], "class_order": [3.0, 3.0, 14.0], "芝ダ": ["芝", "芝", "ダート"], "距離": [1600.0, 1600.0, 2000.0],
                  "ハンデ戦": [0.0, 0.0, 1.0], "馬齢": [2.0, 2.0, 4.0], "通算の出走数": [1.0, 5.0, 9.0], "指数_前走": [np.nan, 50.0, 60.0]}).to_pickle(tmp_path / TABLE / "features.pkl")
    table = race_conditions(tmp_path, np.array([0, 1, 2]), np.array(["a", "a", "b"]))
    assert list(table.columns) == list(CONDITIONS)
    assert table["2歳戦"].tolist() == [1.0, 1.0, 0.0] and table["芝"].tolist() == [0.5, 0.5, -0.5]
    assert table["クラス"].tolist() == pytest.approx([0.0, 0.0, 3.5]) and table["前走の指数が無い馬の割合"].tolist() == pytest.approx([0.5, 0.5, 0.0])


def test_2つの比の差は_合計どうしの比の差になる() -> None:
    days = np.repeat(np.arange(50), 2)
    result = day_ratio_gap_interval(np.full(100, 2.0), np.ones(100), np.ones(100), np.ones(100), days)
    assert result["差"] == pytest.approx(1.0) and result["90%の幅（下）"] == pytest.approx(1.0) and result["片側のp"] <= 0.001


def test_一致の数ごとの表は_対象の組だけを数える() -> None:
    combos = _trio_combos()
    odds = combos.odds.astype(np.float64)
    probability = np.full(len(odds), 0.1)
    tilt = np.array([1.0, 1.0, 1.0, 1.0, 1.5, 1.5, 1.5, 1.5])
    table = group_rows(combos, probability, tilt, odds, np.array([5, 5, 5, 5, 4, 4, 4, 4], dtype=float))
    assert table["一致の数"].tolist() == [4] and table["組"].tolist() == [1.0] and table["見込み"].tolist() == pytest.approx([0.1])


def test_発走前の板を組の表に直すと_市場の確率はレースで合計1になる() -> None:
    pairs = BoardPairs(np.array([202610040101]), np.array([0, 3]), np.array(["2026-10-04"], dtype="datetime64[D]"), np.array([2.0, 4.0, 4.0], dtype=np.float32),
                       np.array([2.0, 5.0, 3.0], dtype=np.float32), np.array([0.5, 0.2, 0.3]), np.array([0.0, 500.0, 0.0], dtype=np.float32),
                       np.array([[1, 2, 3], [2, 1, 3], [3, 1, 2]], dtype=np.uint8), np.zeros((1, 19), dtype=np.float32))
    combos = as_combos(pairs)
    assert combos.q.tolist() == pytest.approx([0.5, 0.25, 0.25]) and combos.odds.tolist() == [2.0, 4.0, 4.0] and combos.payout.tolist() == [0.0, 500.0, 0.0]


def test_線を超えた分の重みが0なら_直したあとの確率は直す前と同じ() -> None:
    combos = _trio_combos()
    logs = np.random.default_rng(2).normal(size=(8, 3))
    base = np.array([1.0, 0.8, 0.5, 0.3])
    plain, shrunk = apply_with_tail(combos, logs, base, 0.1, np.array([1.0, 1.0, 0.0]))
    assert shrunk == pytest.approx(plain) and plain.sum() == pytest.approx(1.0)
    _, lower = apply_with_tail(combos, logs, base, 0.1, np.array([1.0, 1.0, -0.9]))
    top = int(np.argmax(logs @ base[1:]))
    assert lower[top] < plain[top]
