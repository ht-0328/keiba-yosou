"""通知に載せる1レース分の中身（RaceSheet）。どの対象も、strategy.py の判断にこれを足して notice_text.py に渡す。"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

import pandas as pd

import decision
from roughness import Roughness

#: 馬の表に要る列。人気・オッズ・確率は、手元に無ければ NaN のまま渡す（作った値で埋めない）。
COLUMNS = ("horse_no", "frame", "name", "jockey", "rank", "odds", "p_win", "p_top2", "p_top3")


@dataclass(frozen=True)
class RaceSheet:
    venue: str
    number: int
    name: str
    post: str                                  # 「15:40」
    decision: decision.Decision
    horses: pd.DataFrame                       # COLUMNS の列。走る馬だけ
    sold: Collection[str]
    odds_time: str = ""                        # 使ったオッズの発表時刻（「15:26」。無ければ空）
    roughness: Roughness | None = None         # オッズも確率も無いときは None
    record: str = ""                           # この買い方の過去の成績の1行（reports/ から読む）

    def __post_init__(self) -> None:
        missing = set(COLUMNS) - set(self.horses.columns)
        if missing:
            raise ValueError(f"馬の表に足りない列: {sorted(missing)}")

    @property
    def frames(self) -> dict[int, int]:
        return dict(zip(self.horses["horse_no"].astype(int), self.horses["frame"].astype(int)))

    def problems(self) -> list[str]:
        """出してはいけない理由（空なら出してよい）。"""
        return decision.problems(self.decision, self.frames, self.sold)
