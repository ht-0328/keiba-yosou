"""締め切りまでの単勝オッズの動き（log(確定 ÷ 買う時刻)）を予想するモデルの学び方。

過去のレースの表（s03_teacher.py。半年ごとに、それより前の行で学ぶ）と、発走前の通知（live/aimed_kochi.py。その日より前の行で1回学ぶ）で、同じこの学び方を使う。
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

import drift_features

PARAMS = {"objective": "huber", "alpha": 1.0, "learning_rate": 0.05, "num_leaves": 7, "min_data_in_leaf": 100, "feature_fraction": 0.5, "bagging_fraction": 0.8, "bagging_freq": 1,
          "lambda_l2": 20.0, "max_bin": 63, "verbose": -1, "num_threads": 6, "seed": 1}
ROUNDS = 200
#: 動きの答え（対数）を、この幅に収めて学ぶ。
LABEL_CLIP = 2.0


def label(table: pd.DataFrame) -> pd.Series:
    """動きの答え。確定オッズの無い馬と、返還の馬は空。"""
    return np.log(table["final_win"] / table["win"]).where((table["final_win"] > 0) & ~table["refund"])


def fit(rows: pd.DataFrame) -> lgb.Booster:
    """``rows``（材料の列を足した馬の表。drift_features.prepared）の、答えのある行で学ぶ。"""
    answer = label(rows)
    known = rows[answer.notna()]
    return lgb.train(PARAMS, lgb.Dataset(known[drift_features.FEATURES], answer[known.index].clip(-LABEL_CLIP, LABEL_CLIP)), ROUNDS)
