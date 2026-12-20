"""1レースの型ごとの印（◎○▲△△☆注消）と、印ごとの理由。"""

from __future__ import annotations

from dataclasses import dataclass, field

from 今週の予想.mark_rule import NOTE_MARK, OUT_MARK, TOP_MARK, VALUE_MARK

#: 相手（○▲△△）に付ける印の並び。
MATE_MARKS: tuple[str, ...] = ("○", "▲", "△", "△")


@dataclass(frozen=True)
class RaceMarks:
    """``top`` = ◎、``mates`` = ○▲△△ の馬（良い順）、``star`` = ☆ の買い方をする大穴（◎ と同じ馬のこともあり、そのときの印は ◎）、
    ``dangers`` = 消 の馬（印にも買い目にも入れない）、``notes`` = 注 の馬（ひも。AI かロジックが疑ったが消さなかった馬と、見立ての順で
    ○▲△△ の次の馬。◎ の3連単の3着と、大荒れの買い目の相手に入る。超荒れの見込みのレースは、単勝 20〜100倍なら超荒れの買い目の3連複の3頭目に入る）。
    ``buys_top`` は ◎ の買い目（単勝・複勝・馬単・3連単）を買うか（期待値狙い・高配当狙いで、◎ の期待値が線以上のレース）。
    ``reasons`` は 馬番 → その印を付けた理由（◎・☆・注・消 の馬だけ）。
    型を判定できず見立ても無いレースは ``top`` が None で、印は空。
    """

    top: int | None = None
    mates: tuple[int, ...] = ()
    star: int | None = None
    dangers: tuple[int, ...] = ()
    buys_top: bool = False
    reasons: dict[int, str] = field(default_factory=dict)
    notes: tuple[int, ...] = ()

    def as_dict(self) -> dict[int, str]:
        """馬番 → 印（◎○▲△△☆注消 の順）。印が無ければ空。"""
        if self.top is None:
            return {}
        marks = {self.top: TOP_MARK, **dict(zip(self.mates, MATE_MARKS))}
        if self.star is not None and self.star != self.top:
            marks[self.star] = VALUE_MARK
        return {**marks, **{number: NOTE_MARK for number in self.notes}, **{number: OUT_MARK for number in self.dangers}}

    @property
    def top_reason(self) -> str:
        """◎ にした理由（印が無ければ空）。"""
        return self.reasons.get(self.top, "") if self.top is not None else ""
