"""通知に載せる1レース分の中身（RaceSheet）。どの対象も、strategy.py の判断にこれを足して notice_text.py に渡す。"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field

import pandas as pd

import decision
import outlook_marks
from race_kind import RaceKind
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
    single_records: Mapping[str, str] = field(default_factory=dict)   # ◎ の単勝の過去の成績の1行（top_single.key → 文。reports/ から読む）

    def __post_init__(self) -> None:
        missing = set(COLUMNS) - set(self.horses.columns)
        if missing:
            raise ValueError(f"馬の表に足りない列: {sorted(missing)}")

    @property
    def frames(self) -> dict[int, int]:
        return dict(zip(self.horses["horse_no"].astype(int), self.horses["frame"].astype(int)))

    @property
    def race_kind(self) -> RaceKind | None:
        """レースの型（固い・高配当狙い・混戦）と、型で決めた ◎。人気・オッズ・勝つ確率のどれかが無い馬がいれば None。"""
        return outlook_marks.kind(self.decision, self.horses)

    @property
    def shown_marks(self) -> dict[int, str]:
        """通知に出す印（見立ての印。◎ はレースの型で決め、○▲△△ は勝つ確率の順）。決めた方式の印（買う馬の印）は decision.marks。"""
        return outlook_marks.shown(self.decision, self.horses)

    def marked(self, mark: str) -> list[int]:
        """その印の馬（馬番の順）。決めた方式の印か、通知に出す印のどちらかがその印の馬。

        決めた方式の 消（買い目から外した人気馬）や ☆（穴馬）が、通知では別の印（◎○▲△）になっても、「注意する人気馬」「注目の穴馬」の行から落とさない。
        """
        return sorted({number for marks in (self.decision.marks, self.shown_marks) for number, given in marks.items() if given == mark})

    def problems(self) -> list[str]:
        """出してはいけない理由（空なら出してよい）。"""
        return decision.problems(self.decision, self.frames, self.sold)
