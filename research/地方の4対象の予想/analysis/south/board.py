"""買う時刻の1頭1行の表に、自分で学んだ予想を付けた「盤」を作る。バックテストも最後の評価もこれを通す。

- 予想 p_close: 先生（teach.py。確定オッズで「市場からのずれ」を学んだモデル。種 1〜3 の平均）を、締め切りの見立てのオッズに当てたもの。
- 締め切りの見立ての市場 m_close: 買う時刻のオッズ × exp(drift_all)（moves.py）から作った勝つ確率。
- オッズの断面が 20 分より古いレースは入れない（母数には残り、「オッズが古い」として見送る）。
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import setup

import a21_softmax
import ahead
import base
import bench

SEEDS = (1, 2, 3)


def share(values: pd.Series, races: pd.Series) -> pd.Series:
    return values / values.groupby(races).transform("sum")


def one_form(table: pd.DataFrame, form: str, seeds: tuple[int, ...]) -> np.ndarray:
    """1つの形の「市場からのずれ」（種の平均）。``alone`` は、その馬の競馬場のモデルの値だけを使う。"""
    if form != "alone":
        names = [name for name in table if re.fullmatch(f"{form}-s({'|'.join(map(str, seeds))})", name)]
        return table[names].mean(axis=1, skipna=False).to_numpy(float)
    return np.select([table["venue"] == venue for venue in setup.VENUES], [table[f"alone{venue}-s1"] for venue in setup.VENUES], np.nan)


def forecast(table: pd.DataFrame, form: str = "all", seeds: tuple[int, ...] = SEEDS) -> np.ndarray:
    """「市場からのずれ」。``form`` に + を入れると、その形どうしの平均（例: all+south）。"""
    out = np.mean([one_form(table, name, seeds) for name in form.split("+")], axis=0)
    if not np.isfinite(out).all():
        raise ValueError(f"{form} のずれが無い馬が {int((~np.isfinite(out)).sum())} 頭います（先生のモデルがそろう前に forecast.py を流した疑い）")
    return out


def held(last: str) -> set[str]:
    """成績を数えるレース（払戻のある南関東のレース）。"""
    if not last:
        return set(bench.races()["race_id"])
    first, end = ahead.span(last)
    races = pd.read_parquet(base.DATA / "races.parquet")
    return set(races.loc[(races["target"] == setup.TARGET) & (races["date"] >= first) & (races["date"] < end), "race_id"])


def build(offset: int, last: str = "", form: str = "all", seeds: tuple[int, ...] = SEEDS, stale: bool = False) -> pd.DataFrame:
    """``stale`` を真にすると、反対に、オッズが古くて買わないレースだけを返す（見送りの判断に付ける印のため）。"""
    tail = ahead.ending(last)
    table = pd.read_parquet(setup.DATA / f"deck-K{offset}{tail}.parquet")
    old = (table["age"] - offset > base.STALE_MINUTES).groupby(table["race_id"]).transform("all")
    table = table[table["race_id"].isin(held(last)) & (old if stale else table["age"] - offset <= base.STALE_MINUTES)]
    raw = pd.read_parquet(setup.DATA / f"raw-K{offset}{tail}.parquet")
    table = table.merge(pd.read_parquet(setup.DATA / f"moves-K{offset}{tail}.parquet"), on=["race_id", "horse_no"]).merge(raw, on=["race_id", "horse_no"])
    entries = pd.read_parquet(base.DATA / "entries.parquet", columns=["race_id", "horse_no", "frame"]).drop_duplicates(["race_id", "horse_no"])
    table = table.merge(entries, on=["race_id", "horse_no"], how="left").sort_values(["race_date", "race_id", "horse_no"]).reset_index(drop=True)
    table["frame_no"] = table["frame_no"].fillna(table["frame"])
    if table.empty:          # オッズの古いレースが1つも無い期間
        return table.assign(p_close=pd.Series(dtype=float), m_close=pd.Series(dtype=float), paid=pd.Series(dtype=float))
    table["p_close"] = a21_softmax.group_softmax(table["lm"].to_numpy(float) + forecast(table, form, seeds), a21_softmax.race_starts(table["race_id"]))
    table["m_close"] = share(np.exp(table["lm"]), table["race_id"])
    table["paid"] = np.where(table["ran"], table["win_payout"].fillna(0) / 100.0, np.nan)
    return table[table["frame_no"].notna()].reset_index(drop=True)
