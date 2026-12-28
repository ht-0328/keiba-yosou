"""買ったレースの並びから、連敗と落ち込みを数え、同じ力でも起きうる幅を引き直して見積もる部品。

入力は bought.per_race の表（走った順。date・stake・paid・gain・hit）。落ち込みは「それまでのいちばん良い所持金からの減り」。
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def streaks(races: pd.DataFrame, top: int = 3) -> list[dict[str, object]]:
    """長い順の連敗（レースの数・始まりと終わりの日・その間に減った額）。"""
    block = races["hit"].cumsum()[~races["hit"]]
    lost = races[~races["hit"]].groupby(block).agg(連敗=("gain", "size"), 始まり=("date", "first"), 終わり=("date", "last"), 減った額=("gain", "sum"), 開催日=("date", "nunique"))
    return lost.sort_values("連敗", ascending=False, kind="stable").head(top).to_dict("records")


def falls(races: pd.DataFrame, top: int = 3) -> list[dict[str, object]]:
    """大きい順の落ち込み。1つの落ち込みは、いちばん良い所持金を更新してから、次に更新するまで。戻っていなければ「戻った日」は空。"""
    money = np.append(0.0, races["gain"].cumsum().to_numpy())
    peak = np.maximum.accumulate(money)
    dates = ["始め", *races["date"]]
    found = []
    for level in np.unique(peak):
        inside = np.flatnonzero(peak == level)
        bottom = inside[money[inside].argmin()]
        if money[bottom] < level:
            after = inside[-1] + 1
            found.append({"落ち込み": level - money[bottom], "いちばん良かった日": dates[inside[0]], "底の日": dates[bottom], "戻った日": dates[after] if after < len(money) else "", "底までのレース": int(bottom - inside[0]), "戻るまでのレース": int(after - inside[0]) if after < len(money) else None})
    return sorted(found, key=lambda row: -row["落ち込み"])[:top]


def longest(lost: np.ndarray) -> np.ndarray:
    """行ごとの、いちばん長い「続けて True」の長さ。"""
    run = np.zeros(lost.shape[0], dtype=int)
    best = run.copy()
    for at in range(lost.shape[1]):
        run = np.where(lost[:, at], run + 1, 0)
        best = np.maximum(best, run)
    return best


def drawn(races: pd.DataFrame, count: int, rounds: int = 5000, seed: int = 1228) -> pd.DataFrame:
    """買ったレースから ``count`` レースを引き直した世界を ``rounds`` 回作り、連敗・落ち込み・利益・回収率を数える（レースどうしは関係しないと見る）。"""
    pick = np.random.default_rng(seed).integers(0, len(races), (rounds, count))
    gain, stake = races["gain"].to_numpy()[pick], races["stake"].to_numpy()[pick]
    money = np.concatenate([np.zeros((rounds, 1)), gain.cumsum(axis=1)], axis=1)
    return pd.DataFrame({"連敗": longest(~races["hit"].to_numpy()[pick]), "落ち込み": (np.maximum.accumulate(money, axis=1) - money).max(axis=1), "利益": gain.sum(axis=1), "回収率": 1 + gain.sum(axis=1) / stake.sum(axis=1)})
