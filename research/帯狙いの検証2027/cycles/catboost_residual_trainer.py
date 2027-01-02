"""市場の確率を出発点にして、市場の読み違いだけを学ぶ木のモデルを、別のライブラリ（CatBoost）で作る。"""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

#: 学習の値（1通りだけ。結果を見て変えない）。出発点を渡すので、平均から始める仕組みは切る。
PARAMS = {"loss_function": "Logloss", "iterations": 1500, "learning_rate": 0.05, "depth": 6, "l2_leaf_reg": 10.0, "od_type": "Iter", "od_wait": 100,
          "use_best_model": True, "boost_from_average": False, "random_seed": 20270101, "thread_count": 8, "verbose": False, "allow_writing_files": False}
_MISSING = "欠け"


class CatBoostResidualTrainer:
    """``fit_predict`` は、学習の行で学び、止めどきの行で木の数を決め、当てる行の「市場に対する倍率の対数」を返す（``ResidualTrainer`` と同じ約束）。

    名前などの種類の列は、このライブラリの決まった扱い（順に数える目的の統計）に任せる。
    """

    def fit_predict(self, features: pd.DataFrame, label: np.ndarray, start: np.ndarray, train: np.ndarray, valid: np.ndarray,
                    test: np.ndarray) -> tuple[np.ndarray, int]:
        table, names = self._table(features)
        model = CatBoostClassifier(**PARAMS)
        model.fit(Pool(table[train], label=label[train].astype(int), cat_features=names, baseline=start[train]),
                  eval_set=Pool(table[valid], label=label[valid].astype(int), cat_features=names, baseline=start[valid]))
        # 出発点を付けない表に当てるので、返るのは木が足した分だけ（市場に対する倍率の対数）。
        return model.predict(Pool(table[test], cat_features=names), prediction_type="RawFormulaVal"), int(model.get_best_iteration()) + 1

    @staticmethod
    def _table(features: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        """種類の列を文字に直した表（欠けは決まった文字）と、種類の列の名前。"""
        names = [name for name in features.columns if str(features[name].dtype) in ("category", "object", "str", "string")]
        table = features.copy()
        for name in names:
            table[name] = table[name].astype(object).where(table[name].notna(), _MISSING).astype(str)
        return table, names
