"""こわす試験の部品: 区切り以後の結果とオッズを、同じレースの馬どうしででたらめに入れ替える（高知とばんえいの監査で使う）。"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

BET = ["race_id", "ticket", "a", "b", "c", "stake", "kind", "confidence"]


def shuffled(table: pd.DataFrame, columns: list[str], broken: np.ndarray, seed: int = 1228) -> pd.DataFrame:
    """``broken`` の行の ``columns`` を、同じレースの中で、1頭分をひとまとめにして入れ替えた表。"""
    out = table.copy()
    rows = np.flatnonzero(broken)
    races = table["race_id"].to_numpy()[rows].astype(str)
    plain = rows[np.argsort(races, kind="stable")]
    mixed = rows[np.lexsort((np.random.default_rng(seed).random(len(rows)), races))]
    for name in columns:
        values = out[name].to_numpy(copy=True)
        values[plain] = values[mixed]
        out[name] = values
    return out


def different(made: pd.DataFrame, kept: pd.DataFrame) -> list[str]:
    """買い目（券種・組・金額・推奨度）が1つでも違うレース。"""
    left, right = [{race: json.dumps(sorted(part[BET[1:]].astype(str).values.tolist()), ensure_ascii=False) for race, part in table.groupby("race_id")} for table in (made, kept)]
    return sorted(race for race in left.keys() | right.keys() if left.get(race) != right.get(race))
