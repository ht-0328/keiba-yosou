"""いつ見てもよい数え方（``sequential_evidence``）・要るレースの見積もり（``evidence_budget``）・その年の成績で点数の大きさを直す部品（``season_scale``）のテスト。架空の値だけを使う。"""

from __future__ import annotations

import numpy as np
import pytest

from 帯狙いの検証2027.cycles import season_scale as scale
from 帯狙いの検証2027.cycles.conditional_logit import ConditionalLogit
from 帯狙いの検証2027.cycles.evidence_budget import needed_races, pass_chance, payback_races
from 帯狙いの検証2027.cycles.sequential_evidence import NO_START, crossing, evidence_logs, stake_rates, start_from, worst_gaps

_DAYS = np.array(["2026-01-04", "2026-01-04", "2026-01-05", "2026-01-05", "2026-01-11"], dtype="datetime64[D]")


def test_最悪の差は_レースの中でいちばん小さい差になる() -> None:
    assert worst_gaps(np.array([0.1, -0.3, 0.2, -0.05, 0.4]), np.array([0, 3])).tolist() == [-0.3, -0.05]


def test_始めの見込みは_前の期間の数と平均と二乗の平均になる() -> None:
    assert start_from(np.array([0.1, -0.1, 0.3])) == pytest.approx((3.0, 0.1, 0.11 / 3))
    assert start_from(np.empty(0)) == NO_START


def test_最初の開催日は_始めの見込みが無ければ賭けない() -> None:
    gaps = np.array([0.2, 0.1, 0.1, -0.1, 0.1])
    rates = stake_rates(gaps, np.full(5, -0.5), _DAYS)
    assert rates[:2].tolist() == [0.0, 0.0]
    assert rates[2] > 0.0


def test_賭ける割合に_その日とあとの日の結果は入らない() -> None:
    gaps, worst = np.array([0.2, 0.1, 0.1, -0.1, 0.1]), np.full(5, -0.2)
    start = (100.0, 0.01, 0.04)
    before = stake_rates(gaps, worst, _DAYS, start)
    changed = gaps.copy()
    changed[2:] = [5.0, -3.0, 9.0]          # 2日目から先の結果を入れ替える
    after = stake_rates(changed, worst, _DAYS, start)
    assert np.array_equal(before[:4], after[:4])          # 2日目の割合までは1ビットも動かない
    assert before[4] != after[4]


def test_前の日までの平均が負なら賭けない() -> None:
    rates = stake_rates(np.array([-0.2, -0.1, 0.3, 0.3, 0.1]), np.full(5, -0.5), _DAYS)
    assert rates[2] == 0.0 and rates[3] == 0.0


def test_最悪の差が出ても_失うのは元手の半分まで() -> None:
    worst = np.array([-4.0, -4.0, -0.01, -2.0, -8.0])
    rates = stake_rates(np.full(5, 0.5), worst, _DAYS, (1000.0, 0.5, 0.26))
    assert (1.0 + rates * worst >= 0.5 - 1e-12).all()


def test_元手の対数は_走った順の掛け算になる() -> None:
    logs = evidence_logs(np.array([0.5, -0.25, 0.1]), np.array([1.0, 2.0, 0.0]))
    assert np.exp(logs) == pytest.approx([1.5, 0.75, 0.75])


def test_線を超えた最初のレースを返し_超えなければNoneを返す() -> None:
    logs = np.log(np.array([1.0, 25.0, 3.0, 90.0]))
    assert crossing(logs, 20.0) == 1
    assert crossing(logs, 80.0) == 3
    assert crossing(logs, 100.0) is None


def test_差が無い世界では_途中で何度見ても線を超える割合が上限に収まる() -> None:
    rng = np.random.default_rng(3)
    days = np.repeat(np.arange(40), 10)
    wins = rng.random((1500, len(days))) < 0.25
    gaps = np.where(wins, 0.3, -0.1)          # 平均は 0.25 × 0.3 − 0.75 × 0.1 = 0
    peaks = np.array([evidence_logs(row, stake_rates(row, np.full(len(row), -0.1), days, (50.0, 0.01, 0.03))).max() for row in gaps])
    assert (peaks >= np.log(20.0)).mean() <= 0.05


def test_本当に良い形なら_レースがたまると線を超える() -> None:
    rng = np.random.default_rng(4)
    days = np.repeat(np.arange(200), 10)
    gaps = np.where(rng.random(len(days)) < 0.35, 0.3, -0.1)          # 平均 +0.04
    at = crossing(evidence_logs(gaps, stake_rates(gaps, np.full(len(gaps), -0.1), days)), 80.0)
    assert at is not None and at < len(days) / 2


def test_要るレースの見積もりは_いちばん良い割合で積んだときの増え方とほぼ合う() -> None:
    gaps, chance = np.array([0.3, -0.1]), np.array([0.35, 0.65])
    mean, square = float(chance @ gaps), float(chance @ gaps**2)
    growth = float(chance @ np.log1p(mean / square * gaps))
    assert needed_races(mean, np.sqrt(square - mean**2), 20.0) == pytest.approx(np.log(20.0) / growth, rel=0.15)


def test_差が無ければ_線を超える見込みは線の確率と同じで_差が大きいほど上がる() -> None:
    assert pass_chance(0.0, 0.2, 1600, 0.0125) == pytest.approx(0.0125)
    assert 0.0125 < pass_chance(0.005, 0.2, 1600, 0.0125) < pass_chance(0.02, 0.2, 1600, 0.0125) < 1.0


def test_回収率を確かめるのに要る回数は_いちばん良い割合を総当たりで探した値と同じになる() -> None:
    odds, rate = 5.0, 1.1
    shares = np.linspace(0.0005, 0.2, 4000)
    growth = rate / odds * np.log1p(shares * (odds - 1.0)) + (1.0 - rate / odds) * np.log1p(-shares)
    assert payback_races(odds, rate, 20.0) == pytest.approx(np.log(20.0) / growth.max(), rel=1e-3)
    assert payback_races(115.0, 1.2, 20.0) > payback_races(5.0, 1.2, 20.0)


def _season(rng: np.random.Generator, races: int, true_scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """5頭立てのレース: 市場の項・点数の項・当たり・レースの最初の行・開催日。勝ち馬は、点数が ``true_scale`` 倍に効く確率で決まる。"""
    field = 5
    base, tilt = rng.normal(0.0, 0.5, races * field), rng.normal(0.0, 1.0, races * field)
    starts = np.arange(races) * field
    chance = np.exp(base + true_scale * tilt).reshape(races, field)
    picked = (np.cumsum(chance / chance.sum(axis=1, keepdims=True), axis=1) < rng.random(races)[:, None]).sum(axis=1)
    winners = np.zeros(races * field, dtype=bool)
    winners[starts + np.minimum(picked, field - 1)] = True
    return base, tilt, winners, starts, np.arange(races) // 10


def test_始めの見込みは合計1で_倍率1がいちばん高い() -> None:
    chance = np.exp(scale.prior_log(0.3))
    assert chance.sum() == pytest.approx(1.0)
    assert scale.GRID[chance.argmax()] == pytest.approx(1.0)


def test_倍率ごとの当たりの対数は_ロジットの確率と同じになる() -> None:
    base, tilt, winners, starts, _ = _season(np.random.default_rng(1), 6, 1.0)
    logs = scale.grid_winner_logs(base, tilt, winners, starts)
    for column in (0, 20, 40):
        probability = ConditionalLogit.probability(np.column_stack([base, tilt]), np.array([1.0, scale.GRID[column]]), starts)
        assert logs[:, column] == pytest.approx(np.log(probability[winners]))


def test_倍率の見込みに_その日とあとの日の結果は入らない() -> None:
    base, tilt, winners, starts, days = _season(np.random.default_rng(2), 60, 1.0)
    logs = scale.grid_winner_logs(base, tilt, winners, starts)
    whole = scale.day_posteriors(logs, days, 0.3)
    changed = logs.copy()
    changed[days >= 3] = changed[days >= 3][::-1] * 2.0
    assert np.array_equal(whole[days <= 3], scale.day_posteriors(changed, days, 0.3)[days <= 3])
    assert not np.array_equal(whole[days == 4], scale.day_posteriors(changed, days, 0.3)[days == 4])


def test_倍率の見込みは_本当の大きさへ寄っていく() -> None:
    base, tilt, winners, starts, days = _season(np.random.default_rng(5), 1500, 0.5)
    posteriors = scale.day_posteriors(scale.grid_winner_logs(base, tilt, winners, starts), days, 0.5)
    assert np.exp(posteriors[-1]) @ scale.GRID == pytest.approx(0.5, abs=0.12)
    assert np.exp(posteriors[0]) @ scale.GRID == pytest.approx(1.0, abs=0.02)


def test_混ぜた確率は_レースで合計1になり_見込みが1点ならその倍率の確率と同じになる() -> None:
    base, tilt, _, starts, _ = _season(np.random.default_rng(6), 8, 1.0)
    mixed = scale.mixed_probability(base, tilt, np.tile(scale.prior_log(0.5), (len(starts), 1)), starts)
    assert np.add.reduceat(mixed, starts) == pytest.approx(np.ones(len(starts)))
    point = np.full((len(starts), len(scale.GRID)), -np.inf)
    point[:, 20] = 0.0          # 倍率 1.0
    assert scale.mixed_probability(base, tilt, point, starts) == pytest.approx(ConditionalLogit.probability(np.column_stack([base, tilt]), np.array([1.0, 1.0]), starts))


def test_始めの散らばりは_年ごとの大きさがばらつくほど大きく選ばれる() -> None:
    def year(seed: int, true_scale: float) -> np.ndarray:
        base, tilt, winners, starts, _ = _season(np.random.default_rng(seed), 800, true_scale)
        return scale.grid_winner_logs(base, tilt, winners, starts)

    assert scale.likely_spread([year(1, 1.0), year(2, 1.0), year(3, 1.0)]) < scale.likely_spread([year(1, 0.3), year(2, 1.7), year(3, 0.4)])
