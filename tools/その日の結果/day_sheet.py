"""その日の結果の、書いた表の1組。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from 共通.render import Table

from その日の結果.race_result import RaceResult


@dataclass(frozen=True)
class DaySheet:
    """``path`` は表を書いたファイル、``tables`` は書いた表（通知の買い目の表2つと、ほかの買い方の表）、``totals`` は通知の買い目の合計の表、
    ``results`` は表にした（予想の JSON, そのレースの結果）の並び。``estimate`` が真なら、通知の記録を精算した表でなく、
    今の決まりで判定し直した試算。"""

    path: Path
    tables: tuple[Table, ...]
    totals: Table
    results: tuple[tuple[dict[str, Any], RaceResult], ...]
    estimate: bool
