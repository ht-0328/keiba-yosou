"""買う時刻に見えている単勝・複勝・枠連（・馬連）だけから読む、勝つ確率（材料を使わない市場の見立て）。ほかの担当が読み込む部品。

    import pool_market
    p = pool_market.win_probability(live_horses, live_frames, frames, target="南関東", minutes=14, date="2025-08-01", live_quinella=None)   # 馬番 → 勝つ確率（合計 1）

- 買う時刻の単勝の割合は、確定より平ら（人気馬の売れ方が足りない）なので、そのままだと勝つ確率に合わない。枠連・複勝・馬連から読む強さとの差も足して直す。
- 係数は四半期ごとに、それより前のレースだけで学んだもの（c05_market_fit.py）。自分の予想を作るときの出発点（オフセット）や、材料の1つに使える。
- 過去の全レースの値は pool_market.table(対象, 分前)（race_id・horse_no・p_live・p_market）。
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from functools import lru_cache

import numpy as np
import pandas as pd

import pool_paths
import base
import pool_features as features
import pool_payout


def path(target: str, minutes: int):
    return pool_paths.MODELS / f"market-{target}-K{minutes}.json"


@lru_cache(maxsize=None)
def models(target: str, minutes: int) -> dict:
    return json.loads(path(target, minutes).read_text(encoding="utf-8"))


def table(target: str, minutes: int) -> pd.DataFrame:
    """過去の全レースの、その日より前だけで学んだ式の値（発走前のオッズが残っている最初の四半期は無い）。"""
    return pd.read_parquet(pool_paths.DATA / f"market-{target}-K{minutes}.parquet")


def columns(use: features.Board, race: np.ndarray, horse: np.ndarray) -> np.ndarray:
    """log(単勝から読む強さ) と、複勝・枠連・馬連から読む強さとの差。"""
    start = features.log_at(use.strengths["単勝"], (race, horse))
    return np.stack([start, *[np.clip(features.log_at(use.strengths[name], (race, horse)) - start, -2.0, 2.0) for name in ("複勝", "枠連", "馬連")]], axis=1)


def win_probability(live_horses: pd.DataFrame, live_frames: pd.DataFrame | None, frames: Mapping[int, int], target: str, minutes: int, date: str, live_quinella: pd.DataFrame | None = None) -> dict[int, float]:
    use, numbers = pool_payout.board_of_race(live_horses, live_frames, frames, live_quinella)
    race = np.zeros(len(numbers), dtype=int)
    saved = models(target, minutes)
    fitted = saved[pool_payout.quarter(date)]
    weights = fitted["馬連あり"] if use.has_quinella()[0] and "馬連あり" in fitted else fitted["単勝＋複勝＋枠連"]
    p = pool_payout.score(columns(use, race, numbers - 1), np.array(weights), race, 1)
    return {int(number): float(value) for number, value in zip(numbers, p)}


__all__ = ["win_probability", "table", "columns", "models", "path", "base"]
