"""表の画像の買い目の欄に描く1行。"""

from __future__ import annotations

from dataclasses import dataclass

from 発走前の通知 import image_style as style


@dataclass(frozen=True)
class FooterLine:
    """``text`` は左から書く文（色 ``color``・太字 ``bold``）。ほかは表の形の行だけが持つ。

    - ``head``: 文の左の細い列に書く券種（あると、文は券種の列の右から書く）。
    - ``aside``: 文のすぐ右に小さく添える理由。
    - ``points``・``amount``: 右寄せの列に書く点数と金額。
    - ``rule``: 行の上に細い線を引くか（買い方の区切りと、合計の前）。
    """

    text: str
    color: style.Color
    bold: bool
    head: str = ""
    aside: str = ""
    points: str = ""
    amount: str = ""
    rule: bool = False
    #: 券種の列のぶん字下げするか（形の折り返しの2行目から。``head`` は書かない）。
    indented: bool = False
