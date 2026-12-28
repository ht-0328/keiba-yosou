"""交流重賞の本番の部品（graded_*.py・live_graded.py）が、研究の交流重賞のフォルダ（analysis/graded）の部品を読めるようにする。どのファイルも、最初にこれを読み込む。"""

from __future__ import annotations

import sys

import live_places

FOLDER = live_places.ANALYSIS / "graded"
if str(FOLDER) not in sys.path:
    sys.path.insert(0, str(FOLDER))
