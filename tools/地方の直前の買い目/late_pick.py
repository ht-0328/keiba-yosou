"""直前の買い目の1頭ぶん: 単勝を買う馬と、その馬を1着に固定した 馬単・3連単の相手。"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from typing import Any


@dataclass(frozen=True)
class LatePick:
    """``odds`` は決めたときの単勝オッズ（確定ではない）。``exacta_opponents`` は馬単の相手（軸を除いた、全頭の予想の 3着以内の確率の高い順）。
    3連単は2通りの形を持つ。``seconds`` があれば、2着は ``seconds``、3着は ``opponents``（どちらも 3着以内の確率の高い順。同じ馬が 2着と 3着になる組は無い）。
    ``seconds`` が空なら、2着・3着とも ``opponents``（軸を除いた人気順）から取る。これは前の決まりで書いた買い目の形で、読んで成績を数えるために残す。
    単勝だけを買う馬（``LateRule`` の馬単・3連単の線に届かない馬）は、相手が全部空で、馬単と 3連単の組が無い。"""

    horse_no: int
    odds: float
    likeness: float
    payback: float
    opponents: tuple[int, ...]
    exacta_opponents: tuple[int, ...] = ()
    seconds: tuple[int, ...] = ()

    def exactas(self) -> list[tuple[int, int]]:
        """馬単の組（軸 → 相手）。"""
        return [(self.horse_no, second) for second in self.exacta_opponents]

    def trifectas(self) -> list[tuple[int, int, int]]:
        """3連単の組（軸 → 2着 → 3着）。相手が足りなければ空。"""
        if self.seconds:
            return [(self.horse_no, second, third) for second in self.seconds for third in self.opponents if third != second]
        return [(self.horse_no, second, third) for second, third in permutations(self.opponents, 2)]

    def trifecta_places(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """通知に書く、3連単の（2着の相手, 3着の相手）。2着が1頭なら、3着の相手からその馬を除いて見せる。"""
        if not self.seconds:
            return self.opponents, self.opponents
        if len(self.seconds) > 1:
            return self.seconds, self.opponents
        return self.seconds, tuple(no for no in self.opponents if no != self.seconds[0])

    def to_dict(self) -> dict[str, Any]:
        return {"馬番": self.horse_no, "単勝オッズ": self.odds, "買う馬らしさ": round(self.likeness, 4), "戻りの見込み": round(self.payback, 4),
                "相手": list(self.opponents), "馬単の相手": list(self.exacta_opponents), "3連単の2着": list(self.seconds)}

    @classmethod
    def from_dict(cls, body: dict[str, Any]) -> LatePick:
        return cls(int(body["馬番"]), float(body["単勝オッズ"]), float(body["買う馬らしさ"]), float(body["戻りの見込み"]),
                   tuple(int(no) for no in body["相手"]), tuple(int(no) for no in body.get("馬単の相手", [])),
                   tuple(int(no) for no in body.get("3連単の2着", [])))
