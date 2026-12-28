"""高知ファイナルの研究の置き場と、共通部品の読み込み。どのファイルも最初にこれを読み込む。"""

from __future__ import annotations

import sys
from pathlib import Path

_ANALYSIS = Path(__file__).resolve().parents[1]
for _folder in (_ANALYSIS, _ANALYSIS / "kochi"):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))

import base  # noqa: E402
import common  # noqa: E402

TARGET = base.KOCHI_FINAL
OUT = base.REPORTS / "kochi"
DATA = OUT / "data"
DATA.mkdir(parents=True, exist_ok=True)
THREADS = 4
#: 作る・選ぶの初日と、最後の評価の初日。
MAKE_FROM, CHOOSE_FROM, FINAL_FROM = "2020-01-01", "2024-07-01", base.FINAL_FROM
KOCHI = "54"


def table_file(period_end: str = FINAL_FROM) -> Path:
    """馬の材料の表。最後の評価のときだけ、別の名前（終わりの日が違う）のファイルになる。"""
    return DATA / f"table-{period_end}.parquet"


def is_make(date) -> object:
    return (date >= MAKE_FROM) & (date < CHOOSE_FROM)


def is_choose(date) -> object:
    return (date >= CHOOSE_FROM) & (date < FINAL_FROM)
