"""年ごとの組の表（約 300〜470MB の parquet）を、使う列だけの小さい形にしてとっておき、2回目からはそれを読む。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .combo_year import ComboYear
from .obi_rules import MARK_CODES

_COLUMNS = ["rid", "h1", "h2", "h3", "odds", "payout", "q", "hv", "race_date", "m1", "m2", "m3", "pop1", "pop2", "pop3", "rw1", "rt2", "rt3"]
_ARRAYS = ("rids", "starts", "dates", "odds", "payout", "q", "hv", "lr", "h", "m", "pop")
#: 比の下限（0 の対数で -∞ にならないように）。
_FLOOR = 1e-9


class ComboYearCache:
    """``source``（年ごとの parquet の置き場）から読み、``cache``（npz の置き場）にとっておく。"""

    def __init__(self, source: Path, cache: Path) -> None:
        self._source = source
        self._cache = cache

    def load(self, year: int) -> ComboYear:
        path = self._cache / f"trifecta_{year}.npz"
        if not path.exists():
            self._build(year, path)
        with np.load(path) as saved:
            return ComboYear(year, *(saved[name] for name in _ARRAYS))

    def _build(self, year: int, path: Path) -> None:
        parts = [self._part(group) for group in self._groups(year)]
        merged = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
        order = np.argsort(merged["rid"], kind="stable")
        merged = {name: values[order] for name, values in merged.items()}
        rids, starts = np.unique(merged.pop("rid"), return_index=True)
        dates = merged.pop("date")[starts]
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, rids=rids, starts=np.append(starts, len(order)).astype(np.int64), dates=dates, **merged)

    def _groups(self, year: int):
        file = pq.ParquetFile(self._source / f"trifecta_{year}.parquet", read_dictionary=["m1", "m2", "m3"])
        for at in range(file.num_row_groups):
            yield file.read_row_group(at, columns=_COLUMNS).to_pandas()

    @staticmethod
    def _part(frame) -> dict[str, np.ndarray]:
        ratio = frame[["rw1", "rt2", "rt3"]].to_numpy(dtype=np.float64).clip(min=_FLOOR)
        marks = np.column_stack([frame[name].astype(object).map(MARK_CODES).to_numpy(dtype=np.uint8) for name in ("m1", "m2", "m3")])
        return {
            "rid": frame["rid"].to_numpy(dtype=np.int64),
            "date": frame["race_date"].to_numpy(dtype="datetime64[D]"),
            "odds": frame["odds"].to_numpy(dtype=np.float32),
            "payout": frame["payout"].to_numpy(dtype=np.float32),
            "q": frame["q"].to_numpy(dtype=np.float32),
            "hv": frame["hv"].to_numpy(dtype=np.float32),
            "lr": np.log(ratio).sum(axis=1).astype(np.float32),
            "h": frame[["h1", "h2", "h3"]].to_numpy(dtype=np.uint8),
            "m": marks,
            "pop": frame[["pop1", "pop2", "pop3"]].to_numpy(dtype=np.uint8),
        }
