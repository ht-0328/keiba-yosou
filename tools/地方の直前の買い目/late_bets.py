"""1レースの直前の買い目: 型（勝負か見送りか）・印・勝負のレースの買う馬（無ければ理由）。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .late_marks import LateMarks
from .late_notes import LateNotes
from .late_pick import LatePick

STAKE = 100
#: レースの型。勝負のレースだけ買う。材料がそろわず流れを通せなかったレースは ``UNDECIDED``。
BATTLE = "勝負"
SKIP = "見送り"
UNDECIDED = "なし"
#: 今の決まりの名前。ファイルに書いておき、成績を数えるときに、前の決まりで書いたファイル（買う馬の選び方が違う）と分ける。
RULE = "荒れるレースで勝負"


@dataclass(frozen=True)
class LateBets:
    """``announced`` は材料にしたオッズの断面の発表月日時分（MMDDhhmm。無ければ空）。``reason`` は見送りの理由か、出せなかった理由。
    ``closeness`` は線への近さ（``LateRule.closeness``。2つのモデルの値を出せなかったレースは None）。地方の期待度の点数になる。
    ``kind`` はレースの型（``BATTLE``・``SKIP``。流れを通せなかったレースは ``UNDECIDED``）、``marks`` は印（流れを通せなかったレースは None）、
    ``share`` は1〜3番人気の支持（``FavoriteShare``。流れを通せなかったレースは None）。
    ``rule`` は決まりの名前（今の決まりは ``RULE``。前の決まりで書いたファイルを読んだものは、違う名前か空）。
    ``notes`` は一緒に残す記録（入力・目的ごとの候補・モデルの組ごとの判断。``LateNotes``。印と買い目には使わない。前の版で書いたファイルは None）。"""

    picks: tuple[LatePick, ...] = ()
    reason: str = ""
    announced: str = ""
    closeness: float | None = None
    kind: str = ""
    marks: LateMarks | None = None
    share: float | None = None
    rule: str = RULE
    notes: LateNotes | None = None

    @classmethod
    def none(cls, reason: str, notes: LateNotes | None = None) -> LateBets:
        return cls((), reason, kind=UNDECIDED, notes=notes)

    @property
    def empty(self) -> bool:
        return not self.picks

    @property
    def current(self) -> bool:
        """今の決まりで決めたものか（成績は、今の決まりのものだけで数える）。"""
        return self.rule == RULE

    @property
    def points(self) -> int:
        """買い目の点数（単勝・馬単・3連単・ワイド・馬連・3連複の合計）。"""
        return sum(1 + len(pick.exactas()) + len(pick.trifectas()) + 2 * len(pick.duos()) + len(pick.trios()) for pick in self.picks)

    def lines(self, label: Callable[[int], str] = str) -> list[str]:
        """通知に書く行。買う馬ごとに 単勝・馬単（その馬 → 相手）・3連単（その馬 → 2着の相手 → 3着の相手）・
        ワイドと馬連（その馬 − 相手）・3連複（その馬 − 2頭めの相手 − 3頭めの相手）。``label`` は馬番の書き方（通知は印を添える）。"""
        return [line for pick in self.picks for line in self._pick_lines(pick, label)]

    def to_dict(self) -> dict[str, Any]:
        marks = {} if self.marks is None else self.marks.to_dict()
        notes = {} if self.notes is None else self.notes.to_dict()
        return {"決まり": self.rule, "型": self.kind, "買う馬": [pick.to_dict() for pick in self.picks], "理由": self.reason,
                "オッズの発表月日時分": self.announced, "線への近さ": None if self.closeness is None else round(self.closeness, 4),
                "1〜3番人気の支持": None if self.share is None else round(self.share, 4), **marks, **notes}

    @classmethod
    def from_dict(cls, body: dict[str, Any]) -> LateBets:
        picks = tuple(LatePick.from_dict(pick) for pick in body.get("買う馬", []))
        closeness, share = body.get("線への近さ"), body.get("1〜3番人気の支持")
        marks = LateMarks.from_dict(body) if "印" in body else None
        return cls(picks, str(body.get("理由", "")), str(body.get("オッズの発表月日時分", "")), None if closeness is None else float(closeness),
                   str(body.get("型", "")), marks, None if share is None else float(share), str(body.get("決まり", "")),
                   LateNotes.from_dict(body))

    @classmethod
    def _pick_lines(cls, pick: LatePick, label: Callable[[int], str]) -> list[str]:
        axis = label(pick.horse_no)
        lines = [f"単勝 {axis}（決めたときの単勝 {pick.odds:.1f}倍）{STAKE}円"]
        exactas = pick.exactas()
        if exactas:
            lines.append(f"馬単 {axis} → {cls._names(pick.exacta_opponents, label)}（{cls._cost(len(exactas))}）")
        combos = pick.trifectas()
        if combos:
            seconds, thirds = (cls._names(place, label) for place in pick.trifecta_places())
            lines.append(f"3連単 {axis} → {seconds} → {thirds}（{cls._cost(len(combos))}）")
        duos = pick.duos()
        if duos:
            partners = cls._names(pick.pairs, label)
            lines += [f"ワイド {axis} − {partners}（{cls._cost(len(duos))}）", f"馬連 {axis} − {partners}（{cls._cost(len(duos))}）"]
        trios = pick.trios()
        if trios:
            nears, fars = (cls._names(place, label) for place in pick.trio_places())
            lines.append(f"3連複 {axis} − {nears} − {fars}（{cls._cost(len(trios))}）")
        return lines

    @staticmethod
    def _names(numbers: tuple[int, ...], label: Callable[[int], str]) -> str:
        return ",".join(label(no) for no in numbers)

    @staticmethod
    def _cost(points: int) -> str:
        return f"{points}点 {STAKE * points:,}円"
