"""1レースの馬の並び（◎・中央の売れている順・地方の売れている順）と、型を分ける条件。買い方（g_shapes.py）が、過去の数え上げでも並行記録でも同じこれを受け取る。"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

OUTSIDER = 4          # この人気以下を「人気薄」と見る（notice/roughness.py と同じ区切り）


@dataclass(frozen=True)
class Field:
    race_id: str
    ranked: tuple[int, ...]             # 全部の馬番（売れている順）。先頭が ◎
    jra: tuple[int, ...]                # 中央の馬（売れている順。◎ も入る）
    local: tuple[int, ...]              # 地方の馬（売れている順。◎ も入る）
    favorite: float                     # ◎ の単勝
    outsiders: float                    # 4番人気以下が勝つ見込み（単勝の売れ方から）
    distance: int                       # 分からなければ 0
    venue: str

    @classmethod
    def of(cls, race_id: str, horses: pd.DataFrame, distance: int = 0) -> "Field":
        """``horses`` は買う時刻に売れている馬（horse_no・win・is_jra）。同じオッズなら馬番の小さい馬が先。"""
        table = horses[horses["win"] > 0].sort_values(["win", "horse_no"], kind="stable")
        share = 1 / table["win"]
        side = table["is_jra"].astype(bool)
        numbers = table["horse_no"].astype(int)
        return cls(race_id, tuple(numbers), tuple(numbers[side]), tuple(numbers[~side]), float(table["win"].iloc[0]), float(share.iloc[OUTSIDER - 1:].sum() / share.sum()), int(distance), race_id[8:10])

    @property
    def top(self) -> int:
        return self.ranked[0]

    def partners(self, count: int) -> tuple[int, ...]:
        """◎ を除いた中央の馬の、売れている順に ``count`` 頭まで。"""
        return tuple(number for number in self.jra if number != self.top)[:count]

    def best_local(self) -> tuple[int, ...]:
        """◎ を除いた地方の馬で、いちばん売れている馬（いなければ空）。"""
        return tuple(number for number in self.local if number != self.top)[:1]

    def jra_at(self, rank: int) -> tuple[int, ...]:
        """中央の馬の中で ``rank`` 番目（いなければいちばん後ろの中央の馬。中央の馬がいなければ空）。"""
        return self.jra[: rank][-1:]
