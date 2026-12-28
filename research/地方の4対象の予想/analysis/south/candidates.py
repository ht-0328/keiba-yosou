"""買う候補の表（単勝・枠連・枠単）を、買う時刻の馬の表と組の表から作る。

    python candidates.py 10 [12 8]
出力は south/data/cands-K<分>.parquet（race_id・race_date・venue・ticket・a・b・qp・qc・qm・p・pay・ev・final・paid・馬の情報）。
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import setup

import common
import odds
import pair_table
import pair_value
import pools
import pricing
import raw_odds

BATCH = 1000


def bracket_pairs(strength: np.ndarray, frames: np.ndarray, size: int = 8) -> np.ndarray:
    """pools.bracket_pairs と同じ値を、行列の掛け算2回で速く出す（元の式は馬 × 馬 × 枠 × 枠を全部回すので 100 倍ほど遅い）。"""
    member = (frames[:, :, None] == np.arange(1, size + 1)[None, None, :]).astype(float)
    pair = np.swapaxes(member, 1, 2) @ pools.exacta(strength) @ member
    out = np.triu(pair + np.swapaxes(pair, 1, 2), 1)
    index = np.arange(size)
    out[:, index, index] = pair[:, index, index]
    return out


def bracket_strength(horses: pd.DataFrame, offset: int, period: str = "作る＋選ぶ") -> pd.Series:
    """枠連のオッズから読んだ、馬ごとの勝つ確率（同じ枠の中は単勝の比で分ける）。枠連の無いレースは NaN。並びは ``horses`` と同じ。"""
    pools.bracket_pairs = bracket_pairs          # 同じ値を出す速い形に差し替える（このプロセスの中だけ）
    live = odds.live(setup.TARGET, period, offset)[1]
    known = set(live["race_id"])
    ids = [race for race in horses["race_id"].unique() if race in known]
    out = pd.Series(np.nan, index=horses.index)
    for start in range(0, len(ids), BATCH):
        some = pd.Index(ids[start:start + BATCH])
        rows, pairs = horses[horses["race_id"].isin(some)], live[live["race_id"].isin(some)]
        share, frames = np.zeros((len(some), raw_odds.HORSES)), np.zeros((len(some), raw_odds.HORSES), dtype=int)
        at = (some.get_indexer(rows["race_id"]), rows["horse_no"].to_numpy(int) - 1)
        share[at], frames[at] = rows["m_prob"].to_numpy(float), rows["frame_no"].to_numpy(int)
        grid = np.full((len(some), raw_odds.FRAMES, raw_odds.FRAMES), np.nan)
        grid[some.get_indexer(pairs["race_id"]), pairs["a"].to_numpy(int) - 1, pairs["b"].to_numpy(int) - 1] = pairs["odds"].to_numpy(float)
        out.loc[rows.index] = pools.strength_from_brackets(grid, share, frames)[at]
    return out


def single_rows(horses: pd.DataFrame, strength: pd.Series) -> pd.DataFrame:
    """単勝の候補。枠連の無いレースは、枠連の見方の代わりに締め切りの見立てを使う。"""
    strength = strength.where(strength > 0, horses["m_close"])
    return pd.DataFrame({"race_id": horses["race_id"], "race_date": horses["race_date"], "venue": horses["venue"], "ticket": "単勝", "a": horses["horse_no"].astype(int), "b": 0,
                         "qp": horses["p_close"], "qc": horses["m_close"], "qm": horses["m_prob"], "lqp": -np.log(horses["p_close"].clip(lower=1e-9)), "lqc": -np.log(horses["m_close"].clip(lower=1e-9)),
                         "ll": -np.log(strength.clip(lower=1e-9)), "lw": np.log(horses["win"]), "live": horses["win"], "final": horses["final_odds"], "paid": horses["paid"].fillna(0.0)})


def main() -> None:
    common.lower_priority()
    for offset in [int(v) for v in sys.argv[1:]]:
        horses = pair_table.horses(offset)
        horses = horses[horses["frame_no"].notna()].reset_index(drop=True)
        single = single_rows(horses, bracket_strength(horses, offset))
        pairs = pd.read_parquet(setup.DATA / f"pairs-K{offset}.parquet")
        pairs = pair_value.with_terms(pairs[pairs["race_id"].isin(set(horses["race_id"]))])          # 断面が古いレースは horses に入っていない
        table = pricing.walk(pd.concat([single, pairs[pairs["ticket"].isin(["枠連", "枠単"])].assign(lw=np.nan)], ignore_index=True))
        table.to_parquet(setup.DATA / f"cands-K{offset}.parquet", index=False)
        for kind in pricing.VIEWS:
            some = table[table["ticket"] == kind]
            print(f"K={offset} {kind}: {some['race_id'].nunique():,} レース・当たりの対数尤度 "
                  + "・".join(f"{name} 予想 {-part['lqp'].mean():.4f} → 混ぜる {np.log(part['p']).mean():.4f}" for name, (first, end) in setup.PERIODS.items()
                             for part in [some[(some["paid"] > 0) & (some["race_date"] >= first) & (some["race_date"] < end)]]), flush=True)


if __name__ == "__main__":
    main()
