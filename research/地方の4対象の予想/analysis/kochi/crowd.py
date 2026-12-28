"""買う時刻の単勝・枠連・馬連・複勝の売れ方から、馬ごとの強さ（レースの中で合計1）を読んだ表。

``table(minutes)`` は3期間のファイナルの表を返す（1回作ったら data/改善/crowd-K<K>.parquet を使い回す）。列: share=単勝の売れ方、bracket=枠連から読んだ強さ、quinella=馬連から、place=複勝から。
馬連（0B42）は、最後の期間の途中から取っていないので空がある。
"""

from __future__ import annotations

import warnings

import here
import numpy as np
import odds
import pandas as pd
import pools
import seen_periods

HORSES, FRAMES = 18, 8


def filled(shape: tuple[int, ...], spots: tuple[np.ndarray, ...], values: np.ndarray) -> np.ndarray:
    out = np.full(shape, np.nan)
    out[spots] = values
    return out


def pairs_of(minutes: int, period: str) -> pd.DataFrame:
    try:
        return odds.live_quinella(here.TARGET, period, minutes)
    except FileNotFoundError:
        return pd.DataFrame(columns=["race_id", "a", "b", "odds"])


def read(minutes: int, period: str) -> pd.DataFrame:
    """1つの期間の、馬ごとの強さ。"""
    horses, frames, _ = odds.live(here.TARGET, period, minutes)
    entries = odds.entries(here.TARGET, period)[["race_id", "horse_no", "frame"]]
    horses = horses[horses["win"] > 0].merge(entries, on=["race_id", "horse_no"])
    races = np.sort(horses["race_id"].unique())
    at, count = {race: index for index, race in enumerate(races)}, len(races)
    spot = (horses["race_id"].map(at).to_numpy(), horses["horse_no"].to_numpy() - 1)
    win = np.nan_to_num(filled((count, HORSES), spot, 1 / horses["win"].to_numpy()))
    frame = np.nan_to_num(filled((count, HORSES), spot, horses["frame"].to_numpy(dtype=float))).astype(int)
    win /= win.sum(axis=1, keepdims=True)
    middle = np.sqrt(horses["place_low"].clip(1.0) * horses["place_high"].clip(1.0)).to_numpy()
    place = filled((count, HORSES), spot, middle)
    grids = []
    for rows, size in ((frames, FRAMES), (pairs_of(minutes, period), HORSES)):
        rows = rows[rows["race_id"].isin(at)]
        grids.append(filled((count, size, size), (rows["race_id"].map(at).to_numpy(dtype=int), rows["a"].to_numpy(dtype=int) - 1, rows["b"].to_numpy(dtype=int) - 1), rows["odds"].to_numpy(dtype=float)))
    paid = np.where((win > 0).sum(axis=1) >= 8, 3, 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = {"bracket": (pools.strength_from_brackets(grids[0], win, frame), np.isfinite(grids[0]).any(axis=(1, 2))), "quinella": (pools.strength_from_pairs(grids[1], win), np.isfinite(grids[1]).any(axis=(1, 2))),
                 "place": (pools.strength_from_place(place, win, paid), np.isfinite(place).any(axis=1))}
    out = horses[["race_id", "horse_no"]].assign(share=win[spot], period=period)
    return out.assign(**{name: np.where(have[spot[0]], strength[spot], np.nan) for name, (strength, have) in found.items()})


def table(minutes: int) -> pd.DataFrame:
    path = seen_periods.WORK / f"crowd-K{minutes}.parquet"
    if not path.exists():
        seen_periods.read_opened()
        pd.concat([read(minutes, period) for period in seen_periods.PERIODS], ignore_index=True).to_parquet(path, index=False)
    return pd.read_parquet(path)
