"""地方の1レースの通知に載せる中身（見出し・時点・期待度・馬場の傾向・印の順の全頭の表・枠番・推定脚質・買い目）。文と画像の両方がここから作られる。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import pandas as pd

from 今週の予想.forecast_columns import HORSE_NO, MARK
from 今週の予想.mark_rule import NO_MARK

from 地方の直前の買い目.late_bets import SKIP, STAKE, LateBets

from 高知ファイナルの買い目.final_bets import FinalBets

from 発走前の通知.bet_footer import BetFooter
from 発走前の通知.local_expectation import LocalExpectation

#: 買い目の欄の名前（通知の文の見出しと、画像の買い目の欄の札）。
BETS_LABEL = "買い目"
#: 前日の時点の買い目の欄に書く理由。
NOT_RACE_DAY_NOTE = "馬体重が届く前の前日の時点では出さない"


@dataclass(frozen=True)
class LocalRaceCard:
    #: 場と R（例 ``園田 5R``）。レース一覧に無いレースは predict の見出し。
    heading: str
    #: レース名（無ければ空）。
    name: str
    #: 発走時刻（例 ``12:40 発走``。無ければ空）。
    post: str
    #: 時点（``当日の時点`` か ``前日の時点（馬体重が届く前なのでオッズだけ）``）。
    timing: str
    race_day: bool
    #: 印の順（◎○▲△☆注消、最後に無印）に並べた全頭。列名は ``今週の予想.forecast_columns``。
    table: pd.DataFrame
    #: 馬番 → 枠番（馬番の色づけに使う。無い馬は色を付けない）。
    frames: Mapping[int, int]
    #: その日の馬場の傾向の1行（``TrackTendency.text()``。先に終わった同じ芝ダのレースが無ければ空）。
    tendency: str = ""
    #: 馬番 → 推定脚質（逃げ・先行・差し・追込。``RaceStyles.local()``）。過去走の無い馬は入らない。
    styles: Mapping[int, str] = field(default_factory=dict)
    #: 馬番 → 騎手名（略称。``RaceJockeys``）。無い馬は入らない。
    jockeys: Mapping[int, str] = field(default_factory=dict)
    #: レースの期待度（勝負のレースの線への近さの点数と S・A・B・C。``LocalExpectation.of``）。買い目はこれで変えない。
    expectation: LocalExpectation = field(default_factory=lambda: LocalExpectation(None, None))
    #: 直前の買い目（道具「地方の直前の買い目」。型・印・勝負のレースの買い目。当日の時点だけ。ファイルが無ければ None で、文に出さない）。
    late: LateBets | None = None
    #: 高知ファイナルの買い目（道具「高知ファイナルの買い目」。高知のその日の最終レース「ファイナルレース」だけ。ファイルが無ければ None で、文に出さない）。
    kochi_final: FinalBets | None = None

    @property
    def badge(self) -> str:
        """画像の見出しの札（例 ``期待度 A``。出せなければ空）。"""
        return self.expectation.badge()

    @property
    def title(self) -> str:
        """例 ``園田 5R ＨＵＫ企画☆超短距離スーパースプリント（12:40 発走）``。"""
        name = f" {self.name}" if self.name else ""
        post = f"（{self.post}）" if self.post else ""
        return f"{self.heading}{name}{post}"

    @property
    def footer(self) -> BetFooter:
        """画像の買い目の欄。勝負のレースは買い目の行と合計、それ以外は「なし」と理由（見送りの理由・出せなかった理由・前日の時点）。"""
        if self.late is None:
            return BetFooter(BETS_LABEL, notes=() if self.race_day else (NOT_RACE_DAY_NOTE,))
        if self.late.empty:
            return BetFooter(BETS_LABEL, notes=(self.bet_reason,))
        return BetFooter(BETS_LABEL, tuple(self.bet_lines), f"合計 {self.late.points}点 {self.late.points * STAKE:,}円（1点 {STAKE}円）")

    @property
    def bet_lines(self) -> list[str]:
        """勝負のレースの買い目の行（馬番のあとに、その馬の印を添える。例 ``3◎``）。買い目が無ければ空。"""
        if self.late is None:
            return []
        marks = {int(no): mark for no, mark in zip(self.table[HORSE_NO], self.table[MARK]) if pd.notna(no) and mark != NO_MARK}
        return self.late.lines(lambda no: f"{no}{marks.get(no, '')}")

    @property
    def bet_reason(self) -> str:
        """買い目が無い理由。見送りのレースは ``型: 見送り。<線に届かなかったもの>``、型を決められなかったレースはその理由。"""
        if self.late is None:
            return ""
        return f"型: {SKIP}。{self.late.reason}" if self.late.kind == SKIP else self.late.reason
