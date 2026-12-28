"""「学び終えた先の期間」の名前と範囲。最後の評価と、その通し練習だけが使う。

- 最後: 最後の評価の期間。門（final_gate）が開いていなければ止まる。
- 練習: もう数え終えた 2026 年 1〜3 月。最後の評価と同じ道すじを通して、ふつうの道の答えと合うかを確かめるためのもの（門は開けない）。
どちらの係数も、その期間の初日より前のレースだけで決める。
"""

from __future__ import annotations

import setup

import base
import final_gate

LAST, PRACTICE = "最後", "練習"
PRACTICE_SPAN = ("2026-01-01", base.FINAL_FROM)


def span(name: str) -> tuple[str, str]:
    if name == PRACTICE:
        return PRACTICE_SPAN
    final_gate.check(setup.TARGET)
    return base.PERIODS[setup.TARGET][LAST]


def ending(name: str) -> str:
    """保存するファイルの名前の終わり（ふつうの道は空）。"""
    return f"-{name}" if name else ""


def odds_period(name: str) -> str:
    """共通の部品（odds.py）に渡す期間の名前。"""
    return "選ぶ" if name == PRACTICE else name
