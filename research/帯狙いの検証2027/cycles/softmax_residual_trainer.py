"""市場の対数を出発点にして、レースの中の softmax（勝ち馬が選ばれる確率）で市場の読み違いを学ぶ木のモデル（LightGBM）を作る。"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from .residual_trainer import PARAMS

_ROUNDS, _PATIENCE = 2000, 100
_METRIC = "レースの中の対数の損失"


class SoftmaxResidualTrainer:
    """``fit_predict`` は、学習の行で学び、止めどきの行で木の数を決め、当てる行の「市場の対数に足す分」を返す。

    馬を1頭ずつ当てる版（``ResidualTrainer``）と違い、損失は「レースの中で勝ち馬に置いた確率の対数」。相手の点数が上がれば自分の確率が下がる。
    木の学習の値は同じ（目的関数だけを差し替える）。
    """

    def __init__(self, params: dict[str, object] | None = None, rounds: int = _ROUNDS, patience: int = _PATIENCE) -> None:
        self._params, self._rounds, self._patience = params or PARAMS, rounds, patience

    def fit_predict(self, features: pd.DataFrame, won: np.ndarray, log_market: np.ndarray, race_ids: np.ndarray, train: np.ndarray, valid: np.ndarray,
                    test: np.ndarray) -> tuple[np.ndarray, int]:
        """``log_market`` は市場の確率の対数、``race_ids`` は行ごとのレース。``train``・``valid``・``test`` は行の選び方（真偽の並び）。"""
        train_set = lgb.Dataset(features[train], label=won[train].astype(int), init_score=log_market[train], free_raw_data=False)
        valid_set = lgb.Dataset(features[valid], label=won[valid].astype(int), init_score=log_market[valid], reference=train_set)
        train_groups, valid_groups = _RaceGroups(race_ids[train]), _RaceGroups(race_ids[valid])

        def objective(scores: np.ndarray, data: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
            probability = train_groups.softmax(scores)
            return probability - data.get_label(), np.maximum(probability * (1.0 - probability), 1e-9)

        def metric(scores: np.ndarray, data: lgb.Dataset) -> tuple[str, float, bool]:
            return _METRIC, valid_groups.loss(scores, data.get_label() > 0), False

        params = {**self._params, "objective": objective, "metric": "None"}
        model = lgb.train(params, train_set, num_boost_round=self._rounds, valid_sets=[valid_set], feval=metric,
                          callbacks=[lgb.early_stopping(self._patience, verbose=False)])
        rounds = int(model.best_iteration)
        return model.predict(features[test], raw_score=True, num_iteration=rounds), rounds


class _RaceGroups:
    """行ごとのレースから、レースの中の softmax と損失を出す（行の並びはそのまま）。"""

    def __init__(self, race_ids: np.ndarray) -> None:
        _, self._codes = np.unique(race_ids, return_inverse=True)
        self._order = np.argsort(self._codes, kind="stable")
        sorted_codes = self._codes[self._order]
        self._starts = np.flatnonzero(np.append(True, sorted_codes[1:] != sorted_codes[:-1]))

    def softmax(self, scores: np.ndarray) -> np.ndarray:
        top = np.maximum.reduceat(scores[self._order], self._starts)[self._codes]
        shifted = np.exp(scores - top)
        return shifted / np.bincount(self._codes, weights=shifted)[self._codes]

    def loss(self, scores: np.ndarray, won: np.ndarray) -> float:
        """勝ち馬に置いた確率の対数の平均の符号を変えたもの（勝ち馬のいないレースは数えない）。"""
        return float(-np.mean(np.log(np.maximum(self.softmax(scores)[won], 1e-12))))
