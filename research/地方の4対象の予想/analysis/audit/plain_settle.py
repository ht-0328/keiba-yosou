"""精算を、money.py とまったく別のやり方で1点ずつ計算する部品（検算用。速さは考えない）。

- 払戻は、払戻の表の組番の文字（「0307」など）を、そのまま鍵にして引く。
- 返還は、払戻の表の返還の印ではなく、出走馬の異常区分（発走までにいなくなった馬）から組み立てる。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import base

WIDTH = {"枠連": 1, "枠単": 1}
GONE = ("1", "2", "3")          # 出走取消・発走除外・競走除外


@dataclass
class Race:
    """1レースの、検算に使う中身。"""

    paid: dict[tuple[str, str], int]                                    # （券種, 組番の文字）→ 100円あたりの払戻
    frame: dict[int, int]                                               # 馬番 → 枠番（出馬表に載った全部の馬）
    gone: set[int] = field(default_factory=set)                         # いなくなった馬
    sold_after: set[int] = field(default_factory=set)                   # そのうち、発売が始まってからいなくなった馬


def text(ticket: str, numbers: tuple[int, ...]) -> str:
    """買い目を、払戻の表と同じ組番の文字にする。"""
    used = [number for number in numbers if number]
    if ticket in base.UNORDERED:
        used = sorted(used)
    return "".join(str(number).zfill(WIDTH.get(ticket, 2)) for number in used)


def is_refund(ticket: str, numbers: tuple[int, ...], race: Race) -> bool:
    used = [number for number in numbers if number]
    if ticket not in base.FRAME_TICKETS:
        return any(number in race.sold_after for number in used)
    for number in used:
        members = [horse for horse, frame in race.frame.items() if frame == number]
        left = [horse for horse in members if horse not in race.gone]
        lost = [horse for horse in members if horse in race.sold_after]
        if lost and len(left) < used.count(number):                      # 枠の馬がいなくなった・同じ枠どうしの相手がいなくなった
            return True
    return False


def payout(ticket: str, numbers: tuple[int, ...], race: Race) -> int:
    """100円あたりに戻る額（返還は 100。特払は、だれも当てていない券種を買った全部に払う）。"""
    if is_refund(ticket, numbers, race):
        return 100
    special = race.paid.get((ticket, "0" * len(text(ticket, numbers))), 0)
    return race.paid.get((ticket, text(ticket, numbers)), special)
