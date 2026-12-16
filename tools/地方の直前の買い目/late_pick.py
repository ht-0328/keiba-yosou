"""直前の買い目の1頭ぶん: 軸の馬と、その馬から組む 単勝・馬単・3連単・ワイド・馬連・3連複の相手。"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from typing import Any


@dataclass(frozen=True)
class LatePick:
    """``odds`` は決めたときの単勝オッズ（確定ではない）。``opponents`` は相手（○▲△△ の順）。``exacta_opponents`` は馬単の相手。
    3連単は2通りの形を持つ。``seconds`` があれば、2着は ``seconds``、3着は ``opponents``（同じ馬が 2着と 3着になる組は無い）。
    ``seconds`` が空なら、2着・3着とも ``opponents`` から取る。これは前の決まりで書いた買い目の形で、読んで成績を数えるために残す。
    ``pairs`` はワイドと馬連の相手で、3連複は 軸 − ``pairs`` − ``opponents``。``pairs`` が空なら（前の決まりで書いた買い目）、ワイド・馬連・3連複の組は無い。
    相手が全部空の馬は、単勝だけを買う。"""

    horse_no: int
    odds: float
    likeness: float
    payback: float
    opponents: tuple[int, ...]
    exacta_opponents: tuple[int, ...] = ()
    seconds: tuple[int, ...] = ()
    pairs: tuple[int, ...] = ()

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
        return self.seconds, self._beyond(self.seconds)

    def duos(self) -> list[tuple[int, int]]:
        """ワイドと馬連の組（軸 − 相手。馬番の若い順に並べた2頭）。"""
        return [tuple(sorted((self.horse_no, partner))) for partner in self.pairs]

    def trios(self) -> list[tuple[int, int, int]]:
        """3連複の組（軸 − 近い相手 − 相手。馬番の若い順に並べた3頭。同じ組は1つ）。"""
        combos = {tuple(sorted((self.horse_no, near, far))) for near in self.pairs for far in self.opponents if far != near}
        return sorted(combos)

    def trio_places(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """通知に書く、3連複の（2頭めの相手, 3頭めの相手）。2頭めが1頭なら、3頭めの相手からその馬を除いて見せる。"""
        return self.pairs, self._beyond(self.pairs)

    def to_dict(self) -> dict[str, Any]:
        return {"馬番": self.horse_no, "単勝オッズ": self.odds, "買う馬らしさ": round(self.likeness, 4), "戻りの見込み": round(self.payback, 4),
                "相手": list(self.opponents), "馬単の相手": list(self.exacta_opponents), "3連単の2着": list(self.seconds),
                "ワイドと馬連の相手": list(self.pairs)}

    @classmethod
    def from_dict(cls, body: dict[str, Any]) -> LatePick:
        return cls(int(body["馬番"]), float(body["単勝オッズ"]), float(body["買う馬らしさ"]), float(body["戻りの見込み"]),
                   tuple(int(no) for no in body["相手"]), tuple(int(no) for no in body.get("馬単の相手", [])),
                   tuple(int(no) for no in body.get("3連単の2着", [])), tuple(int(no) for no in body.get("ワイドと馬連の相手", [])))

    def _beyond(self, near: tuple[int, ...]) -> tuple[int, ...]:
        """近い相手が1頭なら、相手からその馬を除いた並び。2頭以上なら相手のまま。"""
        return tuple(no for no in self.opponents if no != near[0]) if len(near) == 1 else self.opponents
