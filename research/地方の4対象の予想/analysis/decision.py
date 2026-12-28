"""1レースの判断（印・買い目・推奨度・理由）の形と、出してよいかの検査。本番・並行記録・バックテストで同じものを使う。

どの対象の方式も、``decide(買う時刻に見えている表) -> Decision`` の形の純粋な関数にする（ファイルや時計を読まない）。
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field

import pandas as pd

import base

MARKS = ("◎", "○", "▲", "△", "☆", "注", "消")
NORMAL, FALLBACK, SKIP = "通常", "代替", "見送り"


@dataclass(frozen=True)
class Decision:
    race_id: str
    target: str
    marks: dict[int, str]                                   # 馬番 → 印（印の無い馬は入れない）
    bets: list[tuple[str, int, int, int, int]]              # （券種, a, b, c, 円）。枠連・枠単は枠番
    kind: str = NORMAL                                      # 通常・代替（通常の条件を満たさないときの、前もって確かめた買い目）・見送り
    confidence: str = ""                                    # 推奨度（A〜D など。意味は対象の文書に書く）
    reasons: list[str] = field(default_factory=list)        # 買い目の根拠、または見送りの理由


def problems(decision: Decision, frames: dict[int, int], sold: Collection[str]) -> list[str]:
    """出してはいけない理由の一覧（空なら出してよい）。``frames`` は、発走時に走る馬の 馬番 → 枠番。"""
    found = []
    if set(decision.marks.values()) - set(MARKS):
        found.append("決まっていない印がある")
    if list(decision.marks.values()).count("◎") != 1:
        found.append("◎ が1頭でない")
    if set(decision.marks) - set(frames):
        found.append("走らない馬に印が付いている")
    if decision.kind == SKIP:
        if decision.target in base.ALWAYS:
            found.append("必ず買い目を出す対象なのに見送りになっている")
        return found + (["見送りなのに買い目がある"] if decision.bets else []) + ([] if decision.reasons else ["見送りの理由が無い"])
    if not decision.bets:
        found.append("買い目が無い")
    keys = [bet[:4] for bet in decision.bets]
    if len(keys) != len(set(keys)):
        found.append("同じ買い目が2回ある")
    marked = {number for number, mark in decision.marks.items() if mark != "消"}
    live_frames, marked_frames = set(frames.values()), {frames[number] for number in marked if number in frames}
    for ticket, a, b, c, stake in decision.bets:
        used = [number for number in (a, b, c) if number]
        if ticket not in sold:
            found.append(f"発売の無い券種: {ticket}")
        if stake <= 0 or stake % 100:
            found.append(f"金額がおかしい: {ticket} {stake}")
        if ticket in base.FRAME_TICKETS:
            if len(used) != 2 or set(used) - live_frames or (a == b and list(frames.values()).count(a) < 2):
                found.append(f"無い枠の組: {ticket} {a}-{b}")
            elif set(used) - marked_frames:
                found.append(f"印の無い枠を買っている: {ticket} {a}-{b}")
        elif len(used) != base.SIZE[ticket] or len(set(used)) != len(used) or set(used) - set(frames):
            found.append(f"無い馬番の組: {ticket} {used}")
        elif set(used) - marked:
            found.append(f"印の無い馬か消の馬を買っている: {ticket} {used}")
    return found


def bet_table(decisions: list[Decision]) -> pd.DataFrame:
    """精算の部品（money.py）に渡す買い目の表。"""
    rows = [(decision.race_id, *bet, decision.kind, decision.confidence) for decision in decisions for bet in decision.bets]
    return pd.DataFrame(rows, columns=["race_id", "ticket", "a", "b", "c", "stake", "kind", "confidence"])
