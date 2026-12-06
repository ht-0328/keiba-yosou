"""中央の1レースの通知に載せる中身（見出し・時点・レースの型と実際にやること・馬場の傾向・印の順の全頭の表・枠番・推定脚質・型ごとの買い目）。
文と画像の両方がここから作られる。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import pandas as pd

from 発走前の通知.bet_footer import BetFooter

#: 画像の買い目の欄の札。
FOOTER_LABEL = "買い目"


@dataclass(frozen=True)
class JraRaceCard:
    #: 場と R（例 ``京都 11R``）。レース一覧に無いレースは予想の見出し。
    heading: str
    #: レース名（無ければ空）。
    name: str
    #: 発走時刻（例 ``15:40 発走``。無ければ空）。
    post: str
    #: 時点（例 ``当日の時点``）。
    timing: str
    race_day: bool
    #: レースの型の1行（``TypedForecast.type_line()``。買い目の出るレースは ``型: 混戦 → 期待値狙い（…）``、出ないレースは ``型: 混戦 → 見送り（…）``）。
    type_text: str
    #: 印の順（◎○▲△、最後に無印）に並べた全頭。列名は ``今週の予想.forecast_columns``。印は型ごとの印（``TypeMarks``。型を判定できないレースは前からの印）。
    table: pd.DataFrame
    #: 馬番 → 枠番（馬番の色づけに使う。無い馬は色を付けない）。
    frames: Mapping[int, int]
    #: 型ごとの買い目の中身（``TypeBets.shown``。例 ``馬単 3→7 100円（◎ の期待値 1.08）``）。買わないレースは空。
    bet: str = ""
    #: 型ごとの買い目を、買い方ごとに分けたもの（``TypeBets.parts``。◎ の買い目・☆ の買い目・大荒れの買い目・超荒れの買い目（馬連・3連複）の順。買うものだけ）。
    bet_parts: tuple[str, ...] = ()
    #: 買い目の合計の金額（``TypeBets.yen``。買わなければ 0）。
    bet_yen: int = 0
    #: 買わない理由（``TypeBets.reason``。買うレースは空）。
    bet_reason: str = ""
    #: その日の馬場の傾向の1行（``TrackTendency.text()``。先に終わった同じ芝ダのレースが無ければ空）。
    tendency: str = ""
    #: 馬番 → 推定脚質（逃げ・先行・差し・追込。``RaceStyles``）。過去走の無い馬は入らない。
    styles: Mapping[int, str] = field(default_factory=dict)
    #: 馬番 → 騎手名（略称。``RaceJockeys``）。無い馬は入らない。
    jockeys: Mapping[int, str] = field(default_factory=dict)
    #: 画像の見出しの札（実際にやること。買い目の出るレースは型の狙い（例 ``期待値狙い``）、出ないレースは ``見送り``。型を判定できなければ空）。
    type_badge: str = ""
    #: 危険な人気馬に型の印が付いているときの1行（``TypedForecast.caution``）。無ければ空。
    caution: str = ""
    #: 買い目に印の無い馬が入っているレースの1行（``TypedForecast.bet_note()``。買い目は印からだけ組むので、ふつうは空）。
    bet_note: str = ""

    @property
    def badge(self) -> str:
        """画像の見出しの札（例 ``期待値狙い``。出せなければ空）。"""
        return self.type_badge

    @property
    def title(self) -> str:
        """例 ``京都 11R みやこＳ（15:35 発走）``。"""
        name = f" {self.name}" if self.name else ""
        post = f"（{self.post}）" if self.post else ""
        return f"{self.heading}{name}{post}"

    @property
    def bet_line(self) -> str:
        """通知の文の、買い目の行（買わなければ「買い目: なし（理由）」）。買い方が2つ以上あるレースは、見出しの行の下に、買い方ごとに1行ずつ。"""
        if not self.bet_yen:
            return f"{FOOTER_LABEL}: なし（{self.bet_reason}）" if self.bet_reason else f"{FOOTER_LABEL}: なし"
        head = f"{FOOTER_LABEL}（合計 {self.bet_yen:,}円）:"
        if len(self.bet_parts) < 2:
            return f"{head} {self.bet}"
        return "\n".join([head, *(f"・{part}" for part in self.bet_parts)])

    @property
    def footer(self) -> BetFooter:
        """画像の買い目の欄（型ごとの買い目を買い方ごとに1行ずつと合計。買わないレースは「なし」と理由）。
        印の無い馬が買い目に入っているときの注と、危険な人気馬の注意は、小さく添える。"""
        bought = list(self.bet_parts or (self.bet,)) if self.bet_yen else []
        reason = [self.bet_reason] if not bought and self.bet_reason else []
        notes = [*reason, *(note for note in (self.bet_note, self.caution) if note)]
        total = f"合計 {self.bet_yen:,}円" if bought else ""
        return BetFooter(FOOTER_LABEL, tuple(bought), total, tuple(notes))
