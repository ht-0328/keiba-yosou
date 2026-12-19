"""重賞の型の補正: 単勝の市場の確率に、その重賞の型（勝ち馬の型の数・危険の合図の数・穴の型・来ない型）の重みを足す。"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from 今週の予想.stakes_sign_set import StakesSignSet

#: 重みを 0 に寄せる罰則の強さ。同じ重賞の開催は十数回しかないので、強めにする。
PENALTY = 8.0
#: 学習に要る過去の開催の数。これより少なければ補正しない。
MIN_EDITIONS = 8
#: 列の名前。
BASE_WIN, BASE_TOP3, WIN, TOP3 = "base_win", "base_top3", "sign_win", "sign_top3"
_EDGE = 1e-6


class StakesSignModel:
    """同じ重賞の過去の開催から重みを学び、今回の出走馬の1着の確率と3着以内の確率を出す。

    - 土台: 単勝オッズから出す市場の確率（1着はオッズの逆数をレース内で合計1に、3着以内は1着の確率から順に決める）。
    - 1着: レースの中で比べる形。点 = 土台の1着の確率の対数 ＋ 重み × 型の数。レース内で合計1。
    - 3着以内: 土台の3着以内の確率（対数の比）＋ 重み × 型。レース内の合計が3になるよう全頭を同じ幅でずらす。
    1着と3着以内で別の型を使う（勝ち馬と穴馬は特徴が違う）。重みは勝ち馬（3着以内の馬）の確率の対数の合計を大きくするように決め、
    重みの2乗 × ``PENALTY`` を引いて 0 に寄せる。開催が ``MIN_EDITIONS`` 回に届かなければ学ばない（``fit`` が偽を返す）。

    例: 勝ち馬の型の数の重みが +0.40 なら、型が1つ多い馬の勝つ見込みは市場の約1.5倍になる。
    """

    def __init__(self, signs: StakesSignSet) -> None:
        self._signs = signs
        self._win_weights = np.zeros(len(signs.win_features))
        self._place_weights = np.zeros(len(signs.place_features))

    @property
    def weights(self) -> dict[str, dict[str, float]]:
        """学んだ重み（1着・3着以内ごとに、列 → 重み）。"""
        return {"win": dict(zip(self._signs.win_features, map(float, self._win_weights))),
                "top3": dict(zip(self._signs.place_features, map(float, self._place_weights)))}

    def fit(self, past: pd.DataFrame) -> bool:
        """``past`` は過去の開催の出走馬（型の列つき）。単勝オッズの欠けた馬がいる開催は丸ごと外す（市場の確率を全頭で出すため）。
        着順の無い馬（競走中止など）は、勝っても3着以内に来てもいない馬として数える。"""
        complete = past["win_odds"].gt(0).fillna(False)
        past = past[complete.groupby(past["race_id"]).transform("all")]
        if past["race_id"].nunique() < MIN_EDITIONS:
            return False
        past = self.with_base(past)
        self._win_weights = minimize(self._win_loss, np.zeros(len(self._signs.win_features)), args=(past,), method="BFGS").x
        self._place_weights = minimize(self._place_loss, np.zeros(len(self._signs.place_features)), args=(past,), method="BFGS").x
        return True

    def predict(self, runners: pd.DataFrame) -> pd.DataFrame:
        """``runners`` は今回の出走馬（型の列と単勝オッズつき）。土台と、補正した1着・3着以内の確率の列を足す。"""
        out = self.with_base(runners)
        out[WIN] = self._win_probability(out, self._win_weights)
        out[TOP3] = self._place_probability(out, self._place_weights)
        return out

    @staticmethod
    def with_base(runners: pd.DataFrame) -> pd.DataFrame:
        """単勝オッズから、土台の確率（1着・3着以内）を足す。"""
        out = runners.copy()
        raw = 1 / out["win_odds"].astype(float)
        out[BASE_WIN] = raw / raw.groupby(out["race_id"]).transform("sum")
        out[BASE_TOP3] = out.groupby("race_id")[BASE_WIN].transform(lambda win: top3_from_win(win.to_numpy(float)))
        return out

    def _win_probability(self, runners: pd.DataFrame, weights: np.ndarray) -> np.ndarray:
        score = np.log(runners[BASE_WIN].to_numpy(float)) + runners[self._signs.win_features].to_numpy(float) @ weights
        race = pd.factorize(runners["race_id"])[0]
        peak = np.full(race.max() + 1, -np.inf)
        np.maximum.at(peak, race, score)
        strength = np.exp(score - peak[race])
        return strength / np.bincount(race, weights=strength)[race]

    def _win_loss(self, weights: np.ndarray, past: pd.DataFrame) -> float:
        won = past["finish"].eq(1).fillna(False).to_numpy(bool)
        return float(-np.log(self._win_probability(past, weights)[won]).sum() + PENALTY * (weights ** 2).sum())

    def _place_score(self, runners: pd.DataFrame, weights: np.ndarray) -> np.ndarray:
        return logit(runners[BASE_TOP3].to_numpy(float)) + runners[self._signs.place_features].to_numpy(float) @ weights

    def _place_loss(self, weights: np.ndarray, past: pd.DataFrame) -> float:
        placed = past["finish"].between(1, 3).fillna(False).to_numpy(float)
        chance = expit(self._place_score(past, weights)).clip(1e-9, 1 - 1e-9)
        return float(-(placed * np.log(chance) + (1 - placed) * np.log(1 - chance)).sum() + PENALTY * (weights ** 2).sum())

    def _place_probability(self, runners: pd.DataFrame, weights: np.ndarray) -> np.ndarray:
        score = self._place_score(runners, weights)
        race = pd.factorize(runners["race_id"])[0]
        out = np.empty(len(runners))
        for number in np.unique(race):
            rows = race == number
            out[rows] = expit(score[rows] + _shift(score[rows], min(3, int(rows.sum()))))
        return out


def top3_from_win(win: np.ndarray) -> np.ndarray:
    """1着の確率から3着以内の確率を出す（1着が抜けた残りで、同じ比のまま2着・3着を決める考え方）。"""
    count = len(win)
    out = win.copy()
    for first in range(count):
        rest = 1 - win[first]
        for second in range(count):
            if second == first:
                continue
            both = win[first] * win[second] / rest
            out[second] += both
            left = rest - win[second]
            for third in range(count):
                if third != first and third != second:
                    out[third] += both * win[third] / left
    return out.clip(_EDGE, 1 - _EDGE)


def _shift(score: np.ndarray, total: int) -> float:
    """全頭の点に足す幅。足したあとの確率の合計が ``total`` になる値を、2分して探す。"""
    low, high = -10.0, 10.0
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (low, middle) if expit(score + middle).sum() > total else (middle, high)
    return (low + high) / 2
