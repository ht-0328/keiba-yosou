"""年ごとに推定した重みから、評価する年に使う重み（前の3年の平均）を作る。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .obi_rules import WEIGHT_YEARS


class BlendWeights:
    """``path`` は ``prepare.py`` が書いた ``重み.json``（年 → 3つの重み）。"""

    def __init__(self, path: Path) -> None:
        self._by_year = {int(year): np.array(values, dtype=np.float64) for year, values in json.loads(path.read_text(encoding="utf-8")).items()}

    def for_year(self, year: int) -> np.ndarray:
        """``year`` より前の3年の重みの平均。その年の結果は使わない。"""
        return np.mean([self._by_year[past] for past in range(year - WEIGHT_YEARS, year)], axis=0)

    def first_year(self) -> int:
        """重みを作れるいちばん早い年。"""
        return min(self._by_year) + WEIGHT_YEARS
