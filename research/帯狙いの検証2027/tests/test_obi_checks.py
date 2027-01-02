"""点数の両端の見張り・確率の並びの当てはめ・レースの中の softmax の学び方のテスト。架空のデータだけを使う。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from 帯狙いの検証2027.cycles.market_forecast_logit import MarketForecastLogit
from 帯狙いの検証2027.cycles.score_tail_check import tail_checks
from 帯狙いの検証2027.cycles.softmax_residual_trainer import SoftmaxResidualTrainer

_RACES, _FIELD = 1500, 8


def _logit(probability: np.ndarray) -> np.ndarray:
    return np.log(probability / (1.0 - probability))


def _horses(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """架空の馬: 出発点の確率、本当の上乗せ（logit に足す分）、当たり。"""
    rng = np.random.default_rng(seed)
    start = rng.uniform(0.05, 0.6, 40_000)
    extra = rng.normal(0.0, 0.3, len(start))
    truth = 1.0 / (1.0 + np.exp(-(_logit(start) + extra)))
    return start, extra, rng.random(len(start)) < truth


def test_honest_scores_are_not_flagged() -> None:
    """点数が本当の上乗せそのものなら、両端の実際の数は点数から見た数のとおりで、要確認は出ない。"""
    start, extra, hit = _horses(1)
    checks = tail_checks(extra, hit, start, np.repeat(["前半", "後半"], len(start) // 2))
    assert len(checks) == 4
    assert not checks["要確認"].any()


def test_scores_that_know_the_result_are_flagged() -> None:
    """結果を知っている点数（外れた馬の一部にだけ大きく低い点数を付ける）は、低い端で要確認になる。"""
    start, extra, hit = _horses(2)
    rng = np.random.default_rng(3)
    leaked = np.where(~hit & (rng.random(len(start)) < 0.02), -0.6, extra * 0.2)
    checks = tail_checks(leaked, hit, start, np.repeat("全部", len(start)))
    low = checks[checks["端"] == "低い"].iloc[0]
    assert low["実際の数"] == 0
    assert bool(low["要確認"])


def test_tail_counts_match_the_share() -> None:
    """端に入る馬の数は、渡した割合のとおり。"""
    start, extra, hit = _horses(4)
    checks = tail_checks(extra, hit, start, np.repeat("全部", len(start)), share=0.05)
    assert (checks["馬"] == len(start) // 20).all()


def test_market_forecast_recovers_the_weights() -> None:
    """正解の確率の並びを、決めた重みから作ると、当てはめがその重みを言い当てる。"""
    rng = np.random.default_rng(5)
    features = rng.normal(0.0, 1.0, (_RACES * _FIELD, 2))
    starts = np.arange(0, _RACES * _FIELD, _FIELD)
    weights = np.array([1.1, -0.4])
    target = MarketForecastLogit.probability(features, weights, starts)
    fitted = MarketForecastLogit().fit(features, target, starts)
    assert np.allclose(fitted, weights, atol=1e-3)
    assert np.allclose(target.reshape(_RACES, _FIELD).sum(axis=1), 1.0)


def test_softmax_trainer_learns_what_the_market_misses() -> None:
    """市場が見ていない材料で勝ち馬が決まるとき、レースの中で学ぶモデルは、その材料の大きい馬に足す分を大きく付ける。"""
    rng = np.random.default_rng(6)
    rows = _RACES * _FIELD
    race_ids = np.repeat(np.arange(_RACES), _FIELD)
    hidden = rng.normal(0.0, 1.0, rows)
    strength = rng.normal(0.0, 0.5, rows)
    market = np.exp(strength).reshape(_RACES, _FIELD)
    market = (market / market.sum(axis=1, keepdims=True)).ravel()
    truth = np.exp(strength + 0.8 * hidden).reshape(_RACES, _FIELD)
    truth /= truth.sum(axis=1, keepdims=True)
    winner = np.array([rng.choice(_FIELD, p=row) for row in truth])
    won = (np.arange(rows) % _FIELD) == np.repeat(winner, _FIELD)
    features = pd.DataFrame({"見えていない材料": hidden, "関係の無い材料": rng.normal(0.0, 1.0, rows)})
    train, valid, test = race_ids < 900, (race_ids >= 900) & (race_ids < 1200), race_ids >= 1200

    extra, rounds = SoftmaxResidualTrainer(rounds=200, patience=20).fit_predict(features, won, np.log(market), race_ids, train, valid, test)

    assert rounds >= 1
    assert np.corrcoef(extra, hidden[test])[0, 1] > 0.8
