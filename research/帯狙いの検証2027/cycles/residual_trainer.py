"""市場の確率を出発点にして、市場の読み違いだけを学ぶ木のモデル（LightGBM）を作る。"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

#: 学習の値（1通りだけ。結果を見て変えない）。
PARAMS = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 300, "feature_fraction": 0.5, "bagging_fraction": 0.8,
          "bagging_freq": 1, "lambda_l2": 10.0, "max_bin": 63, "cat_smooth": 50.0, "cat_l2": 10.0, "min_data_per_group": 200, "seed": 20270101,
          "verbosity": -1, "num_threads": 8}
_ROUNDS, _PATIENCE = 2000, 100
_FLOOR = 1e-6


class ResidualTrainer:
    """``fit_predict`` は、学習の行で学び、止めどきの行で木の数を決め、当てる行の「市場に対する倍率の対数」を返す。

    出発点 ``start`` は市場の確率の logit。モデルが出すのは出発点に足す分だけなので、材料が何も言わなければ 0（市場のまま）になる。
    学習の値・木の上限・止めどきの待ちを替えた版は、作るときに渡す（省くと、研究が使ってきた1通り）。
    """

    def __init__(self, params: dict[str, object] | None = None, rounds: int = _ROUNDS, patience: int = _PATIENCE) -> None:
        self._params, self._rounds, self._patience = params or PARAMS, rounds, patience

    def fit_predict(self, features: pd.DataFrame, label: np.ndarray, start: np.ndarray, train: np.ndarray, valid: np.ndarray,
                    test: np.ndarray) -> tuple[np.ndarray, int]:
        model, rounds = self.fit(features, label, start, train, valid)
        return model.predict(features[test], raw_score=True, num_iteration=rounds), rounds

    def fit(self, features: pd.DataFrame, label: np.ndarray, start: np.ndarray, train: np.ndarray, valid: np.ndarray) -> tuple[lgb.Booster, int]:
        """学んだモデルと、止めどきの行で決めた木の数を返す（当てる行をいくつも変えて使うとき用）。"""
        train_set = lgb.Dataset(features[train], label=label[train].astype(int), init_score=start[train], free_raw_data=False)
        valid_set = lgb.Dataset(features[valid], label=label[valid].astype(int), init_score=start[valid], reference=train_set)
        model = lgb.train(self._params, train_set, num_boost_round=self._rounds, valid_sets=[valid_set],
                          callbacks=[lgb.early_stopping(self._patience, verbose=False)])
        return model, int(model.best_iteration)

    def fit_curve(self, features: pd.DataFrame, label: np.ndarray, start: np.ndarray, train: np.ndarray, valid: np.ndarray) -> tuple[lgb.Booster, np.ndarray]:
        """止めずに木の上限まで学び、モデルと、止めどきの行の損失（木の数ごと）を返す（止めどきをあとから決めるとき用）。"""
        train_set = lgb.Dataset(features[train], label=label[train].astype(int), init_score=start[train], free_raw_data=False)
        valid_set = lgb.Dataset(features[valid], label=label[valid].astype(int), init_score=start[valid], reference=train_set)
        history: dict[str, dict[str, list[float]]] = {}
        model = lgb.train(self._params, train_set, num_boost_round=self._rounds, valid_sets=[valid_set], callbacks=[lgb.record_evaluation(history)])
        return model, np.asarray(history["valid_0"]["binary_logloss"])


def stopping_point(losses: np.ndarray, patience: int = _PATIENCE) -> int:
    """損失の並び（木の数ごと）から、``fit`` の止めどきと同じ決まりで木の数を返す（いちばん良い損失が ``patience`` 本のあいだ更新されなければ止める）。"""
    best = 0
    for index, loss in enumerate(losses):
        if loss < losses[best]:
            best = index
        elif index - best >= patience:
            break
    return best + 1


def logit(probability: np.ndarray) -> np.ndarray:
    """確率の logit（0 と 1 の近くは切る）。"""
    clipped = np.clip(probability, _FLOOR, 1.0 - _FLOOR)
    return np.log(clipped / (1.0 - clipped))


def as_categories(features: pd.DataFrame) -> pd.DataFrame:
    """文字の列を、木のモデルが読める種類の列に直す。"""
    for name in features.columns[features.dtypes.astype(str).isin(["str", "object", "string"])]:
        features[name] = features[name].astype("category")
    return features
