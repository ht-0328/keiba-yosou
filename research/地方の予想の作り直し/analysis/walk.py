"""時間の順を守る学習（ウォークフォワード）と、確率の当たり具合を測る部品。"""

from __future__ import annotations

import numpy as np
import pandas as pd


def race_normalize(values: np.ndarray, race: np.ndarray, total: float = 1.0) -> np.ndarray:
    """レースの中の合計が ``total`` になるように割る（1着の確率は 1、3着以内の確率は 3）。3着以内は 1 を超えないように切ってから、もう一度そろえる。"""
    frame = pd.Series(values)
    out = frame / frame.groupby(race).transform("sum") * total
    if total > 1.0:
        for _ in range(3):
            out = out.clip(upper=0.999)
            out = out / out.groupby(race).transform("sum") * total
        out = out.clip(upper=0.999)
    return out.to_numpy()


def race_softmax(score: np.ndarray, race: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """点数（大きいほど強い）を、レースの中の合計が 1 の確率にする。"""
    frame = pd.Series(score * scale)
    shifted = frame - frame.groupby(race).transform("max")
    weight = np.exp(shifted)
    return (weight / weight.groupby(race).transform("sum")).to_numpy()


def fit_scale(score: np.ndarray, race: np.ndarray, won: np.ndarray) -> float:
    """``race_softmax`` の掛け目を、勝ち馬の確率の対数の平均がいちばん大きくなるように決める（1つの数だけ合わせる）。"""
    best, best_value = 1.0, -np.inf
    for scale in np.exp(np.linspace(np.log(0.2), np.log(5.0), 60)):
        p = race_softmax(score, race, scale)
        value = float(np.log(np.clip(p[won == 1], 1e-12, 1)).mean())
        if value > best_value:
            best, best_value = float(scale), value
    return best


def winner_log_likelihood(p: np.ndarray, won: np.ndarray) -> float:
    """勝ち馬に付けた確率の対数の平均（レースごと。0 に近いほど良い）。確率はレースの中で合計 1 にしてから渡す。"""
    return float(np.log(np.clip(p[won == 1], 1e-12, 1)).mean())


def binary_scores(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """馬ごとの Brier と Log loss（小さいほど良い）。"""
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(np.mean((p - y) ** 2)), float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def top_pick_rates(p: np.ndarray, race: np.ndarray, finish: np.ndarray) -> tuple[float, float, float]:
    """レースごとに確率1位の馬（同じ値なら先の行）を選んだときの、勝率・連対率・3着以内率。"""
    frame = pd.DataFrame({"p": p, "race": race, "finish": finish})
    top = frame.loc[frame.groupby("race")["p"].idxmax()]
    return float((top["finish"] == 1).mean()), float((top["finish"] <= 2).mean()), float((top["finish"] <= 3).mean())


def calibration_table(p: np.ndarray, y: np.ndarray, edges: list[float]) -> pd.DataFrame:
    """確率の帯ごとの、平均の予想と実際の率。"""
    band = pd.cut(p, edges, include_lowest=True)
    frame = pd.DataFrame({"band": band, "p": p, "y": y})
    return frame.groupby("band", observed=True).agg(頭数=("y", "size"), 予想の平均=("p", "mean"), 実際の率=("y", "mean")).reset_index()
