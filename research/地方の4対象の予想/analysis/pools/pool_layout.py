"""券種ごとの、オッズのレコードの中の並び方。桁の位置は JV-Data 仕様の O1〜O6 と、地方だけの OA（枠単）と同じ（0 から数える）。

- 1組ぶんは「組番・オッズ・人気順」。複勝とワイドのオッズは、下限と上限の2つ。これが組番の順に、決まった数だけ並ぶ。
- 組番は、馬番なら2けた、枠番なら1けた。枠単と馬単は前が1着、3連単は前から 1・2・3 着。
- オッズは 10 倍した整数。3連単の 9 だけの並びは「999,999.9 倍以上」（そのまま 999,999.9 として返す）。
- オッズの無い組は state で分ける: 無投票（0 だけ）・取消（- か * だけ）。組番も空白の所は、その組が無いので返さない。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

import pool_paths  # noqa: F401
import raw_odds

SOLD, NO_VOTE, SCRATCHED = "あり", "無投票", "取消"
TOTAL_DIGITS = 11
#: 発売フラグの「発売あり」。
OPEN = ord("7")


@dataclass(frozen=True)
class TicketLayout:
    ticket: str
    spec: str                   # レコード種別
    length: int                 # レコードの長さ
    start: int                  # 組の並びの先頭
    count: int                  # 組の数
    legs: tuple[int, ...]       # 組番の桁数（馬または枠ごと）
    odds: int                   # オッズの桁数
    rank: int                   # 人気順の桁数
    total: int                  # 票数合計の先頭
    flag: int = 39              # 発売フラグの位置
    ranged: bool = False        # 下限と上限がある券種か

    @property
    def size(self) -> int:
        return sum(self.legs) + self.odds * (2 if self.ranged else 1) + self.rank

    def table(self, records: Sequence[bytes]) -> pd.DataFrame:
        """レコード（レースごとに1つ）→ 組ごとの表: row（何番目のレコードか）・a・b・c・odds・odds_high・rank・state。"""
        whole = np.frombuffer(b"".join(records), dtype=np.uint8).reshape(len(records), self.length)
        block = whole[:, self.start:self.start + self.count * self.size].reshape(-1, self.size)
        edges = np.cumsum([0, *self.legs])
        legs = [raw_odds.numbers(block[:, first:last]) for first, last in zip(edges[:-1], edges[1:])]
        there = np.isfinite(legs[0])
        at = int(edges[-1])
        low = raw_odds.numbers(block[:, at:at + self.odds])[there]
        high = raw_odds.numbers(block[:, at + self.odds:at + self.odds * 2])[there] if self.ranged else low
        out = pd.DataFrame({"row": np.repeat(np.arange(len(records)), self.count)[there]})
        for name, leg in zip("abc", legs + [np.zeros(len(block))] * (3 - len(legs))):
            out[name] = leg[there].astype(np.int8)
        out["odds"], out["odds_high"] = _times(low), _times(high)
        out["rank"] = np.nan_to_num(raw_odds.numbers(np.where(block == 32, 48, block)[:, -self.rank:])[there]).astype(np.int16)
        out["state"] = np.select([low > 0, low == 0], [SOLD, NO_VOTE], SCRATCHED)
        return out

    def is_sold(self, record: bytes) -> bool:
        return record[self.flag] == OPEN

    def votes(self, record: bytes) -> int | None:
        """票数の合計（100 円単位）。書かれていなければ None。"""
        text = record[self.total:self.total + TOTAL_DIGITS].strip()
        return int(text) if text.isdigit() else None


def _times(value: np.ndarray) -> np.ndarray:
    return np.where(value > 0, value / 10.0, np.nan)


LAYOUTS = {layout.ticket: layout for layout in (
    TicketLayout("単勝", "O1", 962, 43, 28, (2,), 4, 2, 927),
    TicketLayout("複勝", "O1", 962, 267, 28, (2,), 4, 2, 938, flag=40, ranged=True),
    TicketLayout("枠連", "O1", 962, 603, 36, (1, 1), 5, 2, 949, flag=41),
    TicketLayout("枠単", "OA", 693, 40, 64, (1, 1), 6, 2, 680),
    TicketLayout("馬連", "O2", 2042, 40, 153, (2, 2), 6, 3, 2029),
    TicketLayout("馬単", "O4", 4031, 40, 306, (2, 2), 6, 3, 4018),
    TicketLayout("ワイド", "O3", 2654, 40, 153, (2, 2), 5, 3, 2641, ranged=True),
    TicketLayout("3連複", "O5", 12293, 40, 816, (2, 2, 2), 6, 3, 12280),
    TicketLayout("3連単", "O6", 83285, 40, 4896, (2, 2, 2), 7, 4, 83272),
)}
