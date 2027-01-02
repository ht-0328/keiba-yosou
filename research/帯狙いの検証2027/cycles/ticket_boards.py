"""馬連・ワイド・3連複の確定の板（年ごとの全部の組）を、3連単と同じ形（``ComboYear``）で読む。元DB は読まない。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from ..analysis.combo_year import ComboYear

#: 券種の名前 → 板のファイルの名前の始まりと、1つの組の馬の数。
KINDS = {"馬連": ("quinella", 2), "ワイド": ("wide", 2), "3連複": ("trio", 3)}
#: 券種の名前 → 控除の割合（払戻に回らない分）。
TAKEOUT = {"馬連": 0.225, "ワイド": 0.225, "3連複": 0.25, "3連単": 0.275}


def load_board(source: Path, cache: Path, kind: str, year: int) -> ComboYear:
    """``kind``（``KINDS`` の名前）の ``year`` 年の板。``q`` は、オッズの逆数をレースで合計 1 にそろえた市場の確率（ワイドも合計 1）。

    印・人気・予想の比など、3連単の表にだけある列は 0 で埋める（使わない）。小さい形にしてとっておき、2回目からはそれを読む。
    """
    name, size = KINDS[kind]
    path = cache / f"{name}_{year}.npz"
    if not path.exists():
        _build(source / f"{name}_{year}.parquet", path, size)
    with np.load(path) as saved:
        rows = len(saved["odds"])
        blank = np.zeros(rows, dtype=np.float32)
        return ComboYear(year, saved["rids"], saved["starts"], saved["dates"], saved["odds"], saved["payout"], saved["q"], blank, blank, saved["h"],
                         np.zeros((rows, size), dtype=np.uint8), np.zeros((rows, size), dtype=np.uint8))


def _build(source: Path, path: Path, size: int) -> None:
    horses = [f"h{index + 1}" for index in range(size)]
    frame = pq.read_table(source, columns=["rid", *horses, "odds", "payout", "race_date"]).to_pandas()
    frame = frame[frame["odds"] > 0].sort_values("rid", kind="stable").reset_index(drop=True)
    rids, starts = np.unique(frame["rid"].to_numpy(dtype=np.int64), return_index=True)
    inverse = 1.0 / frame["odds"].to_numpy(dtype=np.float64)
    market = inverse / np.repeat(np.add.reduceat(inverse, starts), np.diff(np.append(starts, len(frame))))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, rids=rids, starts=np.append(starts, len(frame)).astype(np.int64), dates=frame["race_date"].to_numpy(dtype="datetime64[D]")[starts],
             odds=frame["odds"].to_numpy(dtype=np.float32), payout=frame["payout"].to_numpy(dtype=np.float32), q=market.astype(np.float32),
             h=frame[horses].to_numpy(dtype=np.uint8))
