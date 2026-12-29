"""南関東の通知の印の空きを埋める（表示だけ。買い目・推奨度・根拠は変えない）。

決めた方式の印（south/strategy.py の marks_for）は、買う組の馬にだけ付く。単勝1点だけを買うレースでは ◎ の1頭にしか印が付かず、通知で相手の馬が分からない。
使っていない ○▲△△ を、印の無い馬に、勝つ確率の高い順に付ける。
"""

from __future__ import annotations

import pandas as pd

#: 埋める印（この順に、勝つ確率の高い馬から付ける）。
PLAIN = ("○", "▲", "△", "△")


def filled(marks: dict[int, str], horses: pd.DataFrame) -> dict[int, str]:
    """``marks``（馬番 → 印）で使っていない ○▲△△ を、印の無い馬に付けた印。もとの印（◎・☆・注・消 も）は変えない。``horses`` は horse_no と p（勝つ確率）の列を持つ。"""
    left = list(PLAIN)
    for mark in marks.values():
        if mark in left:
            left.remove(mark)
    order = horses.assign(horse_no=horses["horse_no"].astype(int)).sort_values(["p", "horse_no"], ascending=[False, True])["horse_no"]
    return marks | dict(zip([int(no) for no in order if int(no) not in marks], left))
