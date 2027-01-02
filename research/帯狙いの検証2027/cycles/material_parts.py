"""新しい材料を作る部品が共通で使う、「その日より前だけ」で作る量の関数。"""

from __future__ import annotations

import numpy as np
import pandas as pd


def earlier_mean(frame: pd.DataFrame, keys: list[str], value: str, mask: np.ndarray | None = None) -> np.ndarray:
    """行ごとの、同じ ``keys`` の「その行の日より前の日」の ``value`` の平均（``mask`` が False の行は平均に入れない）。前の日に値が無ければ NaN。

    ``frame`` は ``date`` の列を持つ。同じ日の値は、どの行の平均にも入らない（同じ日の結果を使わないため）。
    """
    used = frame[value].notna().to_numpy() if mask is None else (mask & frame[value].notna().to_numpy())
    work = pd.DataFrame({name: frame[name].to_numpy() for name in [*keys, "date"]})
    work["total"], work["count"] = np.where(used, frame[value].to_numpy(dtype=float, na_value=0.0), 0.0), used.astype(float)
    daily = work.groupby([*keys, "date"], sort=True)[["total", "count"]].sum()
    levels = list(range(len(keys)))
    before = daily.groupby(level=levels, sort=False).cumsum().groupby(level=levels, sort=False).shift(1)
    mean = (before["total"] / before["count"].where(before["count"] > 0)).rename("mean").reset_index()
    return work[[*keys, "date"]].merge(mean, on=[*keys, "date"], how="left")["mean"].to_numpy()


def sum_before(values: pd.Series, keys: pd.Series) -> pd.Series:
    """同じ ``keys`` の、その行より前の行の ``values`` の合計（最初の行は 0）。行は時刻の順に並んでいること。

    「累計 − その行の値」では出さない。足してから引くと、丸めの誤差にその行の値（= そのレースの結果）が残り、木のモデルがそれを読めてしまう。
    累計を1行ずらして取るので、その行の値は計算を通らない。
    """
    return values.groupby(keys, sort=False).cumsum().groupby(keys, sort=False).shift(1).fillna(0.0)


def recent_mean(frame: pd.DataFrame, value: str, runs: int) -> np.ndarray:
    """行ごとの、同じ馬の「その走より前の ``runs`` 走」の ``value`` の平均（``frame`` は発走時刻の順・``horse_id`` の列を持つ）。"""
    before = frame[value].astype(float).groupby(frame["horse_id"], sort=False).shift(1)
    rolled = before.groupby(frame["horse_id"], sort=False).rolling(runs, min_periods=1).mean()
    return rolled.reset_index(level=0, drop=True).reindex(frame.index).to_numpy(dtype=float)


def field_rank(frame: pd.DataFrame, value: str) -> np.ndarray:
    """レースの中の、小さい順の順位（1 がいちばん小さい。値の無い馬は NaN）。"""
    return frame.groupby("race_id", sort=False)[value].rank(method="min").to_numpy(dtype=float)


def slope(x: np.ndarray, y: np.ndarray, least: int = 8) -> float:
    """y の x への傾き（値のそろった組が ``least`` 未満か、x に散らばりが無ければ NaN）。"""
    known = np.isfinite(x) & np.isfinite(y)
    if known.sum() < least:
        return float("nan")
    centered = x[known] - x[known].mean()
    spread = float((centered ** 2).sum())
    return float((centered * (y[known] - y[known].mean())).sum() / spread) if spread > 0 else float("nan")
