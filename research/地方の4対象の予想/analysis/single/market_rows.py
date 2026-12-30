"""買う時刻のオッズの断面から、馬ごとの市場の列（単勝・複勝・市場の割合・券種ごとの強さ・前の時刻の割合・断面の古さ）を作る。

過去のレースの表（s02_table.py。保存した断面から）と、発走前の通知（live/aimed_kochi.py。届いた発表から）で、同じこの部品を使う。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import base
import pools
import raw_odds

HORSES = raw_odds.HORSES
KEYS = ["race_id", "horse_no"]


def frames_of(entries: pd.DataFrame, ids: pd.Series) -> np.ndarray:
    """レース × 18 頭の枠番（いない馬は 0）。"""
    out = np.zeros((len(ids), HORSES), dtype=int)
    row = pd.Series(np.arange(len(ids)), index=ids.to_numpy())
    known = entries[entries["race_id"].isin(row.index) & entries["horse_no"].between(1, HORSES)]
    out[row[known["race_id"]].to_numpy(), known["horse_no"].to_numpy() - 1] = known["frame"].to_numpy()
    return out


def long(ids: pd.Series, **grids: np.ndarray) -> pd.DataFrame:
    """レース × 18 頭の表を、馬ごとの行にする。"""
    out = pd.DataFrame({"race_id": np.repeat(ids.to_numpy(), HORSES), "horse_no": np.tile(np.arange(1, HORSES + 1), len(ids))})
    for name, grid in grids.items():
        out[name] = grid.reshape(-1)
    return out


def shares_at(raw: pd.DataFrame, name: str) -> pd.DataFrame:
    """前の時刻の単勝の割合（オッズの動きを見るため）。``raw`` は race_id・raw（単複枠の断面）。断面が無ければ、列だけの空の表。"""
    if raw.empty:
        return pd.DataFrame({"race_id": pd.Series(dtype=str), "horse_no": pd.Series(dtype=int), name: pd.Series(dtype=float)})
    raw = raw.reset_index(drop=True)
    return long(raw["race_id"], **{name: pools.shares(raw_odds.parse_o1(raw["raw"])["win"])})


def pair_rows(pairs: pd.DataFrame, race: pd.Series, share: np.ndarray) -> pd.DataFrame:
    """馬連の断面から見た強さ（q_quinella）と、2着以内の割合（pair_top2。合計 2）。馬連の断面が無ければ、列だけの空の表（発走前は取っていない）。"""
    if pairs.empty:
        return pd.DataFrame({"race_id": pd.Series(dtype=str), "horse_no": pd.Series(dtype=int), "q_quinella": pd.Series(dtype=float), "pair_top2": pd.Series(dtype=float)})
    grid = raw_odds.parse_o2(pairs["raw"])["quinella"]
    pair_share = pools.shares(grid)
    start = pd.DataFrame(share, index=race.to_numpy()).loc[pairs["race_id"]].to_numpy()
    return long(pairs["race_id"], q_quinella=pools.strength_from_pairs(grid, start), pair_top2=pair_share.sum(axis=2) + pair_share.sum(axis=1))


def table(now: pd.DataFrame, pairs: pd.DataFrame, earlier: dict[str, pd.DataFrame], entries: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """買う時刻のオッズの列。単勝オッズのある馬だけ。断面が古すぎるレース（base.STALE_MINUTES）は入れない。

    ``now``・``pairs`` は race_id・minutes_before・raw（単複枠・馬連の、買う時刻の断面）。``earlier`` は列の名前 → 前の時刻の単複枠の断面（race_id・raw）。
    ``entries`` は race_id・horse_no・frame（枠連の強さに使う。空なら作らない）。
    """
    age = now["minutes_before"] - minutes
    print(f"買う時刻の断面: {len(now):,} レース・古すぎる {int((age > base.STALE_MINUTES).sum()):,} レースを外す", flush=True)
    raw, age = now[age <= base.STALE_MINUTES].reset_index(drop=True), age[age <= base.STALE_MINUTES].to_numpy()
    parsed, race = raw_odds.parse_o1(raw["raw"]), raw["race_id"]
    share = pools.shares(parsed["win"])
    middle = np.where(share > 0, np.sqrt(parsed["place_low"] * parsed["place_high"]), np.nan)
    q_place = pools.strength_from_place(middle, share, np.where((share > 0).sum(axis=1) >= 8, 3, 2))
    sold = np.isfinite(parsed["bracket"]).reshape(len(raw), -1).any(axis=1) & bool(len(entries))          # 枠番の無い対象（対象外）では、枠連の強さを作らない
    q_bracket = np.where(sold[:, None], pools.strength_from_brackets(parsed["bracket"], share, frames_of(entries, race)), np.nan)
    out = long(race, win=parsed["win"], place_low=parsed["place_low"], place_high=parsed["place_high"], m=share, q_place=q_place, q_bracket=q_bracket)
    out["snap_age"] = np.repeat(age, HORSES)
    fresh = pairs[pairs["race_id"].isin(race) & (pairs["minutes_before"] - minutes <= base.STALE_MINUTES)].reset_index(drop=True)
    out = out.merge(pair_rows(fresh, race, share), on=KEYS, how="left")
    for name, part in earlier.items():
        out = out.merge(shares_at(part[part["race_id"].isin(race)], name), on=KEYS, how="left")
    return out[np.isfinite(out["win"])].reset_index(drop=True)
