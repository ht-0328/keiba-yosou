"""発走10分前の3連単の板と確定の板を、組ごとに並べた表（予想は使わない。市場だけ）。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .research_period import check_before_fix

_TRIFECTA, _WIN = "3連単", "単勝"
#: 板と払戻のオッズは 10倍した整数で入っている。
_SCALE = 10.0
_MAX_NO = 18


@dataclass(frozen=True)
class BoardPairs:
    """1行 = 1つの組（レースの順。``starts[i]:starts[i+1]`` が i 番目のレース）。

    - ``odds10``: 発走10分前の3連単のオッズ。``final``: 確定の3連単のオッズ。``q_final``: 確定の市場の確率（確定の板の全部の組でそろえた値）。
    - ``h``: 1〜3着に置いた馬の馬番（行, 3）。``win10``: （レースの数, 19）の発走10分前の単勝オッズ（いない馬は NaN）。
    - ``payout``: 確定の払戻（100円あたり。外れは 0）。
    発走10分前の板にあって確定の板に無い組（取消の馬を含む組）は入れない。
    """

    rids: np.ndarray
    starts: np.ndarray
    dates: np.ndarray
    odds10: np.ndarray
    final: np.ndarray
    q_final: np.ndarray
    payout: np.ndarray
    h: np.ndarray
    win10: np.ndarray

    @property
    def race_count(self) -> int:
        return len(self.rids)

    def race_of_row(self) -> np.ndarray:
        return np.repeat(np.arange(self.race_count), np.diff(self.starts))


def load_board_pairs(late: Path, cache: Path) -> BoardPairs:
    """``late`` は ``10分前.pkl``・``板_3連単.npz``・``払戻.pkl`` の置き場。1回作ったら ``cache`` の npz から読む。"""
    path = cache / "発走前と確定の板.npz"
    if not path.exists():
        _build(late, path)
    with np.load(path) as saved:
        pairs = BoardPairs(*(saved[name] for name in ("rids", "starts", "dates", "odds10", "final", "q_final", "payout", "h", "win10")))
    check_before_fix(pairs.dates, "発走前と確定の板")
    return pairs


def _build(late: Path, path: Path) -> None:
    early = pd.read_pickle(late / "10分前.pkl")
    board = early[(early["kind"] == _TRIFECTA) & (early["odds"] > 0)]
    board = pd.DataFrame({"rid": board["rid"].astype(np.int64), "combo": board["combo"].astype(np.int64), "odds10": board["odds"] / _SCALE})
    rids = np.sort(board["rid"].unique())
    with np.load(late / "板_3連単.npz") as saved:
        keep = np.isin(saved["rid"], rids)
        final = pd.DataFrame({"rid": saved["rid"][keep], "combo": saved["combo"][keep].astype(np.int64), "final": saved["odds"][keep] / _SCALE})
    final = final[final["final"] > 0]
    inverse = 1.0 / final["final"]
    final["q_final"] = inverse / inverse.groupby(final["rid"]).transform("sum")
    pays = pd.read_pickle(late / "払戻.pkl")
    pays = pays[pays["kind"] == _TRIFECTA]
    pays = pd.DataFrame({"rid": pays["rid"].astype(np.int64), "combo": pays["combo"].astype(np.int64), "payout": pays["pay"].astype(np.float64)})
    merged = board.drop_duplicates(["rid", "combo"]).merge(final, on=["rid", "combo"], how="inner").merge(pays.drop_duplicates(["rid", "combo"]), on=["rid", "combo"], how="left")
    merged = merged.sort_values(["rid", "combo"], kind="stable").reset_index(drop=True)
    kept, starts = np.unique(merged["rid"].to_numpy(), return_index=True)
    win = early[(early["kind"] == _WIN) & (early["odds"] > 0) & early["rid"].astype(np.int64).isin(kept)]
    table = np.full((len(kept), _MAX_NO + 1), np.nan)
    table[np.searchsorted(kept, win["rid"].astype(np.int64).to_numpy()), win["combo"].to_numpy(dtype=np.int64)] = win["odds"].to_numpy() / _SCALE
    combo = merged["combo"].to_numpy()
    dates = np.array([f"{str(rid)[:4]}-{str(rid)[4:6]}-{str(rid)[6:8]}" for rid in kept], dtype="datetime64[D]")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, rids=kept, starts=np.append(starts, len(merged)).astype(np.int64), dates=dates, odds10=merged["odds10"].to_numpy(dtype=np.float32),
             final=merged["final"].to_numpy(dtype=np.float32), q_final=merged["q_final"].to_numpy(dtype=np.float64),
             payout=merged["payout"].fillna(0.0).to_numpy(dtype=np.float32),
             h=np.column_stack([combo // 10000, combo // 100 % 100, combo % 100]).astype(np.uint8), win10=table.astype(np.float32))
