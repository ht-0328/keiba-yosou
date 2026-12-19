"""中央の1レースの通知に載せる中身（見出し・時点・レースの型と実際にやること・馬場の傾向・印の順の全頭の表・枠番・推定脚質・型ごとの買い目）。
文と画像の両方がここから作られる。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import pandas as pd

from 今週の予想.bet_group import BetGroup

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
    #: レースの型の1行（``TypedForecast.type_line()``。買い目の出るレースは ``型: 期待値狙い（…）``、出ないレースは ``型: 期待値狙い → 見送り（…）``）。
    type_text: str
    #: 印の順（◎○▲△、最後に無印）に並べた全頭。列名は ``今週の予想.forecast_columns``。印は型ごとの印（``TypeMarks``。型を判定できないレースは前からの印）。
    table: pd.DataFrame
    #: 馬番 → 枠番（馬番の色づけに使う。無い馬は色を付けない）。
    frames: Mapping[int, int]
    #: 型ごとの買い目を、買い方ごとに分けたもの（``TypeBets.groups``。◎ の買い目・☆ の買い目・大荒れの買い目・超荒れの買い目（馬連・3連複）・
    #: 重賞の買い目の順。買うものだけ）。買わないレースは空。
    bet_groups: tuple[BetGroup, ...] = ()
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
    #: 買い目に添える1行（``TypedForecast.bet_note()``。見送りのロジックで買わなかった買い目と理由・大荒れ（超荒れ）の見込みなのに
    #: その買い目を買わない理由・買い目に印の無い馬が入っているレースの知らせ。無ければ空）。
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
    def bet_lines(self) -> list[str]:
        """通知の文の、買い目の行。合計の行の下に、買い方ごとの見出し（太字の名前・点数・金額・理由）と、券種と形ごとの1行
        （2点以上の形は点数を添える）。買わなければ「買い目: なし（理由）」の1行。

        例::

            買い目（合計 4,000円）
            **◎ の買い目**（6点 4,000円。◎ の期待値 1.31）
            ・単勝 5 1,000円
            ・複勝 5 1,000円
            ・馬単 1着流し 5 → 2・3・8・11 各 500円（4点）
        """
        if not self.bet_groups:
            return [f"{FOOTER_LABEL}: なし（{self.bet_reason}）" if self.bet_reason else f"{FOOTER_LABEL}: なし"]
        lines = [f"{FOOTER_LABEL}（合計 {self.bet_yen:,}円）"]
        for group in self.bet_groups:
            lines.append(f"**{group.name}**（{group.total}。{group.note}）")
            lines += [f"・{row.ticket_type} {row.shape} {row.amount}" + (f"（{row.points}点）" if row.points > 1 else "")
                      for row in group.rows]
        return lines

    @property
    def footer(self) -> BetFooter:
        """画像の買い目の欄（型ごとの買い目を、買い方ごとの見出しと、券種と形ごとの1行で。買わないレースは「なし」と理由）。
        印の無い馬が買い目に入っているときの注と、危険な人気馬の注意は、小さく添える。"""
        reason = [self.bet_reason] if not self.bet_groups and self.bet_reason else []
        notes = [*reason, *([self.bet_note] if self.bet_note else [])]
        return BetFooter(FOOTER_LABEL, notes=tuple(notes), groups=self.bet_groups)
