"""表の画像の下に描く買い目の欄（札の名前・買い目・合計・添える理由）。中央と地方の両方が同じ形で渡す。"""

from __future__ import annotations

from dataclasses import dataclass

from 今週の予想.bet_group import BetGroup


@dataclass(frozen=True)
class BetFooter:
    #: 欄の左の札の文字（例 ``印の買い目``・``買い目``）。
    label: str
    #: 券種ごとの買い目の行（地方・ばんえい。長い行は画像の側で「・」の区切りで折り返す）。
    lines: tuple[str, ...] = ()
    #: 合計の行（例 ``合計 12点 1,200円（1点 100円）``）。``lines`` の買い目が無ければ空。
    total: str = ""
    #: 添える理由（1つ1行）。
    notes: tuple[str, ...] = ()
    #: 買い方ごとの買い目（中央）。画像は買い方ごとの見出しと、券種と形ごとの1行の表の形に描き、合計もここから出す。
    groups: tuple[BetGroup, ...] = ()

    @property
    def none(self) -> bool:
        """買い目が無いか（画像には「なし」と描く）。"""
        return not self.lines and not self.groups
