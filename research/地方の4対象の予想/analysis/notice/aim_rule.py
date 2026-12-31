"""単勝の狙い馬の選び方の決まり（対象ごとに1つ。close_value.py が持つ）。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AimRule:
    line: float                    # 締め切りの見立ての期待値が、これ以上の馬だけ
    chance_min: float              # 予想の勝つ確率が、これ以上の馬だけ
    means: str                     # 通知に出す、選び方の言い方
    stay: float | None = None      # オッズの動きの予想（対数）が、これ以上の馬だけ（None なら見ない）
    teacher: str = "both"          # 予想の勝つ確率に使う先生の形（all = 全場で学んだもの・both = 全場と南関東の平均）
    open_only: bool = False        # 固い型のレース（race_kind.py の「固い」）では選ばない
    tickets: tuple[str, ...] = ()  # 狙い馬で買う券種（1点 100 円ずつ）。空なら買い目は無く、印にだけ使う
