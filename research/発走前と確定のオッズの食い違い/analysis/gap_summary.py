"""レースごとの予想の違いを、1行にまとめる。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .race_gap import RaceGap


class GapSummary:
    """``row`` は、2つの状態の予想の違い（``RaceGap``）の並びを、表の1行（辞書）にする。割合は ``%`` の文字、差は小数。"""

    def row(self, label: str, gaps: Sequence[RaceGap]) -> dict[str, Any]:
        marks = sum(gap.marks for gap in gaps)
        return {
            "比べ": label, "レース": len(gaps),
            "◎ が同じ": _share(sum(gap.same_top for gap in gaps), len(gaps)),
            "印が同じ（◎○▲△☆注）": _share(sum(gap.same_marks for gap in gaps), marks),
            "消が同じ": _share(sum(gap.same_danger for gap in gaps), len(gaps)),
            "3着以内の確率の差": _mean([gap.top3_gap for gap in gaps]),
            "1着の確率の差": _mean([gap.win_gap for gap in gaps]),
            "単勝オッズのずれ": _mean([gap.odds_gap for gap in gaps]),
        }


def _share(count: int, total: int) -> str:
    return f"{count / total:.1%}" if total else "-"


def _mean(values: Sequence[float | None]) -> float | None:
    """値のあるものの平均（小数4桁）。1つも無ければ None。"""
    known = [value for value in values if value is not None]
    return round(sum(known) / len(known), 4) if known else None
