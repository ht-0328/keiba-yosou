"""買う時刻の表・予想・払戻・返還を読む部品。最後の評価の期間は、名指しで頼まれたときだけ返す。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402
import settle  # noqa: E402

#: 期間の名前 → (初日, 最終日の次の日)。
PERIODS = {"作る": ("2024-07-01", common.VALID_FROM), "選ぶ": (common.VALID_FROM, common.TEST_FROM), "作る＋選ぶ": ("2024-07-01", common.TEST_FROM),
           "最後": (common.TEST_FROM, "2099-01-01"), "だれも見ていない": (common.FRESH_FROM, "2099-01-01")}
LEGACY_PAY = common.PROJECT / "reports" / "地方の12分前の材料で買う" / "pay.pkl"


def period_mask(dates: pd.Series, period: str) -> pd.Series:
    first, end = PERIODS[period]
    return (dates >= first) & (dates < end)


def deck(offset: int = 12, period: str = "作る＋選ぶ", seed: int = 1) -> pd.DataFrame:
    """買う時刻の表に、2段目の予想（a09 の出力）を付けたもの。``period`` の外の行は返さない。"""
    table = pd.read_parquet(common.DATA / f"deck-K{offset}.parquet")
    table = table[period_mask(table["race_date"], period)]
    stage = common.DATA / f"stage2-K{offset}-s{seed}.parquet"
    if stage.exists():
        table = table.merge(pd.read_parquet(stage), on=["race_id", "horse_no"], how="left")
    return table.reset_index(drop=True)


def payouts() -> pd.DataFrame:
    """払戻の表（a04 の出力。まだ無ければ、過去の研究が貯めた分で代える）。"""
    path = common.DATA / "payouts.parquet"
    if path.exists():
        return pd.read_parquet(path)
    legacy = pd.read_pickle(LEGACY_PAY)
    parts = []
    for ticket, table in legacy.items():
        keys = np.array([list(key[1:]) + [0] * (4 - len(key)) for key in table], dtype="int64").reshape(len(table), 3)
        if ticket in settle.UNORDERED:
            used = np.sort(np.where(keys > 0, keys, 10 ** 6), axis=1)
            keys = np.where(used == 10 ** 6, 0, used)
        parts.append(pd.DataFrame({"race_id": [str(key[0]) for key in table], "ticket": ticket, "a": keys[:, 0], "b": keys[:, 1], "c": keys[:, 2],
                                   "payout": np.fromiter(table.values(), dtype="float64", count=len(table))}))
    return pd.concat(parts, ignore_index=True)


def refunds(table: pd.DataFrame) -> pd.DataFrame:
    """返還になる馬。元DB の返還の表があれば足し、無くても「買う時刻にオッズがあって、出走しなかった馬」は返還と見る。"""
    gone = table.loc[~table["ran"], ["race_id", "horse_no"]]
    path = common.DATA / "refunds.parquet"
    if path.exists():
        gone = pd.concat([gone, pd.read_parquet(path)], ignore_index=True).drop_duplicates()
    return gone


def universe(table: pd.DataFrame) -> settle.Universe:
    races = table.drop_duplicates("race_id")[["race_id", "race_date", "venue", "m_field", "m_top1", "m_top3"]].copy()
    races["predictable"] = True
    return settle.Universe(races)


def normalize_in_race(table: pd.DataFrame, name: str, total: float = 1.0) -> np.ndarray:
    """レースの中の合計が ``total`` になるように割る。"""
    values = table[name].clip(lower=1e-6)
    out = values / values.groupby(table["race_id"]).transform("sum") * total
    if total > 1:
        for _ in range(3):
            out = out.clip(upper=0.98)
            out = out / out.groupby(table["race_id"]).transform("sum") * total
        out = out.clip(upper=0.98)
    return out.to_numpy()
