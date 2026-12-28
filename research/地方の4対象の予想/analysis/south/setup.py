"""南関東の研究の置き場と、共通部品・前の研究の部品を読み込めるようにする準備。"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE, HERE.parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import base  # noqa: E402

TARGET = base.SOUTH
OUT = base.REPORTS / "south"
DATA = OUT / "data"
TRIED = OUT / "試した方式.csv"
#: 成績を見てよい2つの期間と、その中の半年ごとの区切り。
PERIODS = {name: base.PERIODS[TARGET][name] for name in ("作る", "選ぶ")}
HALVES = {"24年後半": ("2024-07-01", "2025-01-01"), "25年前半": ("2025-01-01", "2025-07-01"), "25年後半": ("2025-07-01", "2026-01-01"), "26年1〜3月": ("2026-01-01", "2026-04-01")}
VENUES = ("浦和", "船橋", "大井", "川崎")
SEEDS_THREADS = 4
