"""単勝の票の割合から、組の券種を世間がどう買うか（票の割合）を見積もる部品。

確定オッズのある過去（2019〜2023 年）で、「単勝の票の割合の並び → その券種の票の割合」の形だけを学ぶ。馬ごとの事情は入れない。
使うときは、買う時刻から見込んだ締め切りの単勝の割合を入れる（馬単・ワイド・3連複・3連単の発走前オッズは過去に無いため）。
"""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

import base

RATE = {"単勝": 0.80, "複勝": 0.80, "枠連": 0.75, "馬連": 0.75, "馬単": 0.75, "ワイド": 0.75, "3連複": 0.725, "3連単": 0.725}
#: 割合の合計（ワイドは1レースで3組当たるので、見込みの払戻は 払戻率 × 1/3 ÷ 割合 になる）。
WINNERS = {"ワイド": 3}
ORDERED = ("馬単", "3連単")
PARAMS = {"objective": "regression", "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 300, "verbose": -1, "num_threads": 4, "seed": 1}
TREES = 250


def harville(share: np.ndarray) -> np.ndarray:
    import combo

    return combo.order_probabilities(share / share.sum())[1]


def inputs(table: pd.DataFrame, share: dict[str, np.ndarray], ticket: str) -> pd.DataFrame:
    """``table`` は1つの券種の組（race_id・a・b・c・h＝単勝の割合から素直に出した組の確率・heads）。``share`` は レース → 馬番で引く単勝の割合。"""
    grid = np.stack([share[race] for race in table["race_id"].unique()])
    row = pd.factorize(table["race_id"])[0]
    size = base.SIZE[ticket]
    values = np.stack([grid[row, table[name].to_numpy()] for name in ("a", "b", "c")[:size]], axis=1)
    if ticket not in ORDERED:
        values = -np.sort(-values, axis=1)
    out = pd.DataFrame({f"l{at + 1}": np.log(np.clip(values[:, at], 1e-4, None)) for at in range(size)})
    out["lh"] = np.log(np.clip(table["h"].to_numpy(), 1e-9, None))
    out["heads"] = table["heads"].to_numpy(dtype=float)
    return out.astype("float32")


def save(model: lgb.Booster, path: Path) -> None:
    path.write_text(model.model_to_string(), encoding="utf-8")


def load(path: Path) -> lgb.Booster:
    return lgb.Booster(model_str=path.read_text(encoding="utf-8"))
