"""担当5（券種の部品）の置き場と、共通部品の読み込み。このフォルダに __init__.py を置かない（前の研究の pools.py を隠してしまうため）。"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE, HERE.parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import base  # noqa: E402

REPORT = base.REPORTS / "pools"
DATA = REPORT / "data"
MODELS = REPORT / "models"
for folder in (DATA, MODELS):
    folder.mkdir(parents=True, exist_ok=True)
