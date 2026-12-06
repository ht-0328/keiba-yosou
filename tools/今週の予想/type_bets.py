"""レースの型ごとの買い目: 印からだけ組む（自信ありは馬単 ◎→○、混戦・荒れるは期待値が線以上の ◎ の単勝と馬単、荒れるは ☆ の単勝と3連複。
3連複が大荒れの見込みのレースは、どの型でも、馬連か3連複の印の組を別の1行で足す。超荒れの見込みのレースは、どの型でも、
穴の馬を軸にした馬連と3連複を別の行で足す）。"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any

from 今週の予想.bet_shapes import BetShapes
from 今週の予想.big_upset_pick import BigUpsetPick
from 今週の予想.corrected_win import corrected_values
from 今週の予想.forecast_columns import PUBLIC_RULE
from 今週の予想.huge_upset_pick import HUGE_UPSET, LONGSHOT_WORDS, QUINELLA, HugeUpsetPick
from 今週の予想.race_marks import RaceMarks
from 今週の予想.race_type import CONFIDENT, UPSET, RaceType

#: 1点の金額（円）。
STAKE_YEN = 100
#: 自信ありで買う線: ◎（勝つ確率1位の馬）の期待値（直した1着の確率 × 単勝オッズ）。
CONFIDENT_VALUE_LINE = 1.05
#: 混戦・荒れるで、期待値1位の馬（公開ルールの直した ◎）を ◎ にして単勝と馬単を買う線（その馬の期待値）。
OPEN_VALUE_LINE = 1.20
#: ☆ の線（荒れるのレースだけ）: この人気より下（6番人気以下）で、期待値がこの値以上の馬。☆ の単勝と、3連複 ☆−◎○▲ を買う。
STAR_POPULARITY = 6
STAR_VALUE_LINE = 1.10
#: 券種の名前（払戻を引くときの名前）。
WIN, EXACTA, TRIO = "単勝", "馬単", "3連複"
#: 買い方ごとの書き方をつなぐ字。
_PART_JOIN = " ／ "
#: 買い方1つぶん: 精算に使う点（券種の名前, 組番, 金額）の並びと、通知の書き方。
_Part = tuple[tuple[tuple[str, str, int], ...], str]


@dataclass(frozen=True)
class TypeBets:
    """1レースの、型ごとの買い目（1点 ``STAKE_YEN`` 円）。印（``RaceMarks``）からだけ組み、印の無い馬は買わない。買わないレースは ``tickets`` が空で、
    ``reason`` に理由。``parts`` は買い方ごとの書き方（◎ の買い目・☆ の買い目の順。買うものだけ）。

    - 自信あり（的中狙い）: ◎（勝つ確率1位の馬）の期待値が ``CONFIDENT_VALUE_LINE`` 以上のとき、馬単 ◎→○（勝つ確率2位の馬）の1点。
    - 混戦（期待値狙い）: ◎ を買うレース（期待値1位の馬の期待値が ``OPEN_VALUE_LINE`` 以上）は、単勝 ◎ と 馬単 ◎→○▲△△（見立ての順）。
    - 荒れる（高配当狙い）: 混戦と同じ ◎ の買い目に、☆ がいれば 単勝 ☆ と 3連複 ☆−◎○▲ の2頭（3点）。☆ の買い方をする大穴が ◎ 自身
      （◎ の単勝を買わないレース）なら、単勝 ◎ と 3連複 ◎−○▲△ の2頭（3点）。
    - 大荒れ（型を問わず、3連複の荒れ具合が大荒れの見込みのレース）: ``BigUpsetPick`` が選んだ組（◎ が見立てでも上位で自信があれば
      馬連 ◎−印 の割安な組、自信がなければ3連複の ◎か○を含む印の組）。型の買い目と別の1行にし、``upset_tickets`` にその点を分けて持つ
      （その日の結果で分けて数える）。
    - 超荒れ（型を問わず、3連複の荒れ具合が超荒れの見込みのレース）: ``HugeUpsetPick`` が選んだ組（馬連 穴−強い人気馬 と、3連複 穴−◎○▲−
      消を除いた全頭）。穴の馬と3連複の3頭目には印の無い馬も入る（超荒れのレースは、印の馬だけの組では過去に取れなかった）。
      型の買い目と別の行にし、``huge_tickets`` にその点を分けて持つ。超荒れの買い目は、ほかの買い目のあと（いちばん後ろ）に並べる。
    線の決め方と過去の成績は、設計書「買うレースと買い目を決める」08 の 2 の「レースの型と買い目」。

    例: 荒れるで ◎ が 5番・期待値 1.31、○▲△△ が 3・8・11・2、☆ が 13 なら
    「単勝 5 100円 ／ 馬単 1着流し 5 → 2・3・8・11 各 100円（5点 500円。◎ の期待値 1.31） ／ 単勝 13 100円 ／ 3連複 … 各 100円（4点 400円。☆ の期待値 1.18）」。
    """

    tickets: tuple[tuple[str, str, int], ...]
    parts: tuple[str, ...] = ()
    reason: str = ""
    upset_tickets: tuple[tuple[str, str, int], ...] = ()
    huge_tickets: tuple[tuple[str, str, int], ...] = ()

    @classmethod
    def of(cls, forecast: dict[str, Any], race_type: RaceType, marks: RaceMarks) -> TypeBets:
        if not race_type.judged or marks.top is None:
            return cls((), (), race_type.reason or "型を判定できない")
        upset = BigUpsetPick.of(forecast, marks)
        upset_part = _upset_part(upset) if upset.combos else None
        huge = HugeUpsetPick.of(forecast, marks)
        huge_parts = _huge_parts(huge)
        level_reason = upset.reason or huge.reason
        if race_type.kind == CONFIDENT:
            part, reason = _confident_part(forecast, marks)
            return cls._joined([part, upset_part, *huge_parts], _joined_reason(reason, level_reason), upset_part, huge_parts)
        parts = [_value_part(forecast, marks) if marks.buys_top else None,
                 _star_part(forecast, marks) if race_type.kind == UPSET and marks.star is not None else None, upset_part, *huge_parts]
        return cls._joined(parts, _joined_reason(_skip_reason(forecast, race_type), level_reason), upset_part, huge_parts)

    @property
    def yen(self) -> int:
        return sum(yen for _, _, yen in self.tickets)

    @property
    def type_bought(self) -> bool:
        """型の買い目（大荒れ・超荒れの買い目のほかの買い目）を買うか。"""
        return len(self.tickets) > len(self.upset_tickets) + len(self.huge_tickets)

    @property
    def mark_tickets(self) -> tuple[tuple[str, str, int], ...]:
        """印から組んだ点（超荒れの買い目のほかの点。超荒れの買い目は穴の馬と全頭を使うので、印の無い馬が入る）。"""
        return self.tickets[:len(self.tickets) - len(self.huge_tickets)]

    @property
    def shown(self) -> str:
        """買い方ごとの書き方を1行につないだもの。買わなければ空。"""
        return _PART_JOIN.join(self.parts)

    def line(self) -> str:
        """通知の1行（例 ``買い目（合計 100円）: 馬単 3→7 100円（◎ の期待値 1.08）``）。買わなければ「買い目: なし（理由）」。"""
        if not self.tickets:
            return f"買い目: なし（{self.reason}）"
        return f"買い目（合計 {self.yen:,}円）: {self.shown}"

    def stakes(self) -> list[tuple[str, str, int]]:
        """精算に使う、（券種の名前, 組番, 金額）の並び。買わなければ空。"""
        return list(self.tickets)

    def upset_stakes(self) -> list[tuple[str, str, int]]:
        """大荒れの買い目だけの、精算に使う並び。買わなければ空。"""
        return list(self.upset_tickets)

    def huge_stakes(self) -> list[tuple[str, str, int]]:
        """超荒れの買い目だけの、精算に使う並び。買わなければ空。"""
        return list(self.huge_tickets)

    @classmethod
    def _joined(cls, parts: list[_Part | None], reason: str, upset_part: _Part | None = None, huge_parts: list[_Part] | None = None) -> TypeBets:
        """買い方ごとの点と書き方を1つにまとめる。買うものが1つも無ければ、買わない理由だけ。"""
        bought = [part for part in parts if part is not None]
        if not bought:
            return cls((), (), reason)
        return cls(tuple(ticket for tickets, _ in bought for ticket in tickets), tuple(text for _, text in bought), "",
                   upset_part[0] if upset_part is not None else (), tuple(ticket for tickets, _ in huge_parts or [] for ticket in tickets))


def _confident_part(forecast: dict[str, Any], marks: RaceMarks) -> tuple[_Part | None, str]:
    """自信ありの買い目（馬単 ◎→○ の1点）と、買わないときの理由。"""
    top = marks.top
    value = corrected_values(forecast).get(top)
    if value is None or not marks.mates:
        return None, "◎ の単勝オッズが無い"
    if value < CONFIDENT_VALUE_LINE:
        return None, f"◎ の期待値 {value:.2f}。{CONFIDENT_VALUE_LINE:.2f} 以上で買う"
    second = marks.mates[0]
    return (((EXACTA, _code(top, second), STAKE_YEN),), f"{EXACTA} {top}→{second} {STAKE_YEN:,}円（◎ の期待値 {value:.2f}）"), ""


def _upset_part(pick: BigUpsetPick) -> _Part:
    """大荒れの買い目: 選んだ組（馬連か3連複）を各 ``STAKE_YEN`` 円。"""
    tickets = tuple((pick.ticket_type, "".join(f"{number:02d}" for number in combo), STAKE_YEN) for combo in pick.combos)
    shape = BetShapes().text(["-".join(str(number) for number in combo) for combo in pick.combos])
    return tickets, f"{pick.ticket_type} {shape} 各 {STAKE_YEN:,}円（{len(tickets)}点 {len(tickets) * STAKE_YEN:,}円。{pick.why}）"


def _huge_parts(pick: HugeUpsetPick) -> list[_Part]:
    """超荒れの買い目: 馬連 穴−強い人気馬（強い人気馬がいれば）と、3連複 穴−◎○▲−消を除いた全頭を、それぞれ各 ``STAKE_YEN`` 円の1行。"""
    if not pick.found:
        return []
    longshots = "・".join(str(number) for number in pick.longshots)
    lines = [(QUINELLA, pick.quinellas, f"3連複は{HUGE_UPSET}の見込み。穴 {longshots}（{LONGSHOT_WORDS}）− 強い人気馬"),
             (TRIO, pick.trios, f"3連複は{HUGE_UPSET}の見込み。穴 − ◎○▲ − 消を除いた全頭")]
    parts = []
    for ticket_type, combos, why in lines:
        if not combos:
            continue
        tickets = tuple((ticket_type, "".join(f"{number:02d}" for number in combo), STAKE_YEN) for combo in combos)
        shape = BetShapes().text(["-".join(str(number) for number in combo) for combo in combos])
        parts.append((tickets, f"{ticket_type} {shape} 各 {STAKE_YEN:,}円（{len(tickets)}点 {len(tickets) * STAKE_YEN:,}円。{why}）"))
    return parts


def _joined_reason(reason: str, level_reason: str) -> str:
    """買わない理由に、大荒れ・超荒れの買い目を買わない理由（その見込みのレースだけ）を足す。"""
    return f"{reason}。{level_reason}" if level_reason else reason


def _value_part(forecast: dict[str, Any], marks: RaceMarks) -> _Part:
    """◎ を買うレースの買い目: 単勝 ◎ と、馬単 ◎→○▲△△。"""
    top = marks.top
    value = float((forecast.get(PUBLIC_RULE) or {})["value"])
    tickets = ((WIN, f"{top:02d}", STAKE_YEN), *((EXACTA, _code(top, mate), STAKE_YEN) for mate in marks.mates))
    exacta = BetShapes().text([f"{top}→{mate}" for mate in marks.mates])
    return tickets, (f"{WIN} {top} {STAKE_YEN:,}円 ／ {EXACTA} {exacta} 各 {STAKE_YEN:,}円"
                     f"（{len(tickets)}点 {len(tickets) * STAKE_YEN:,}円。◎ の期待値 {value:.2f}）")


def _star_part(forecast: dict[str, Any], marks: RaceMarks) -> _Part:
    """☆ の買い目: 単勝 ☆ と、3連複 ☆−◎○▲ の2頭（☆ と、◎○▲ のうち2頭の組。3点）。☆ の買い方をする大穴が ◎ 自身なら、相手は ○▲△。"""
    star = marks.star
    trio = tuple(marks.mates[:3]) if star == marks.top else (marks.top, *marks.mates[:2])
    combos = [tuple(sorted((star, first, second))) for first, second in combinations(trio, 2)]
    tickets = ((WIN, f"{star:02d}", STAKE_YEN), *((TRIO, "".join(f"{number:02d}" for number in combo), STAKE_YEN) for combo in combos))
    shape = BetShapes().text(["-".join(str(number) for number in combo) for combo in combos])
    value = corrected_values(forecast).get(star, 0.0)
    return tickets, (f"{WIN} {star} {STAKE_YEN:,}円 ／ {TRIO} {shape} 各 {STAKE_YEN:,}円"
                     f"（{len(tickets)}点 {len(tickets) * STAKE_YEN:,}円。{'◎' if star == marks.top else '☆'} の期待値 {value:.2f}）")


def _skip_reason(forecast: dict[str, Any], race_type: RaceType) -> str:
    """混戦・荒れるで買わない理由。"""
    judged = forecast.get(PUBLIC_RULE) or {}
    if judged.get("ready"):
        reason = f"期待値1位の {int(judged['top'])} の期待値 {float(judged['value']):.2f}。{OPEN_VALUE_LINE:.2f} 以上で単勝と馬単を買う"
    else:
        reason = str(judged.get("reason") or "期待値1位の馬を決められない")
    if race_type.kind == UPSET:
        reason += f"。☆（{STAR_POPULARITY}番人気以下で期待値 {STAR_VALUE_LINE:.2f} 以上の馬）もいない"
    return reason


def _code(first: int, second: int) -> str:
    """馬単の組番（1着・2着の順に2桁ずつ）。"""
    return f"{first:02d}{second:02d}"
