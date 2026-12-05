"""レースをいくつかに分けて、そのうちの1つを選ぶ。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .notified_race import NotifiedRace


@dataclass(frozen=True)
class RaceParts:
    """``count`` 個に分けたうちの ``index`` 番め（1 から）。同時に動かすプロセスに、レースを重ならないように配るのに使う。"""

    index: int
    count: int

    @classmethod
    def parse(cls, text: str) -> RaceParts:
        """``2/3`` の形から作る。形が違う・範囲の外なら ``ValueError``。"""
        index, _, count = text.partition("/")
        if not (index.isdigit() and count.isdigit()) or not 1 <= int(index) <= int(count):
            raise ValueError(f"分け方は 2/3 のように書いてください: {text}")
        return cls(int(index), int(count))

    @property
    def label(self) -> str:
        """フォルダの名前に使える形（``2of3``）。"""
        return f"{self.index}of{self.count}"

    def of(self, races: Sequence[NotifiedRace]) -> list[NotifiedRace]:
        """この部分に入るレース。渡された順に1つずつ順番に配る（どの部分もレースの数がほぼ同じになる）。"""
        return list(races)[self.index - 1::self.count]
