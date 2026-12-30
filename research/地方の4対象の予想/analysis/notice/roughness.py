"""荒れやすさ: 4番人気以下の馬が勝つ見込み（勝つ確率の合計）で、堅い・ふつう・荒れやすい の3つに分ける。

通知では、買う時刻の単勝の売れ方（オッズ）だけから出した見込みで分ける（その対象の中での比べ）。◎ の決め方を変える「レースの型」（race_kind.py。予想の確率で決める）とは別のもの。

区切りは対象ごとに、「作る」の期間のレースを3等分する値（n01_roughness_lines.py が reports/ に書く）。買うかどうかの判断には使わない。
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

FROM_RANK = 4
NAMES = ("堅い", "ふつう", "荒れやすい")


@dataclass(frozen=True)
class Roughness:
    chance: float          # 4番人気以下が勝つ見込み
    name: str

    def text(self) -> str:
        return f"{self.name}（オッズから見た {FROM_RANK}番人気以下が勝つ見込み {self.chance:.0%}）"


def outsider_chance(ranks: pd.Series, wins: pd.Series) -> float:
    """4番人気以下の馬の、勝つ確率の合計（全頭の合計を 1 にそろえてから）。"""
    return float(wins[ranks >= FROM_RANK].sum() / wins.sum())


def judge(chance: float, lines: tuple[float, float]) -> Roughness:
    return Roughness(chance, NAMES[int(chance >= lines[0]) + int(chance >= lines[1])])
