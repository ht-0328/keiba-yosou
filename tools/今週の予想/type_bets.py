"""レースの型ごとの買い目: 印からだけ組む（◎ の期待値が線以上なら ◎ の単勝・複勝・馬単・3連単、☆ がいれば ☆ の単勝・複勝・3連複。
3連複が大荒れ・超荒れの見込みのレースは、その買い目を別の行で足す。的中狙いのレースは印の買い目を出さない）。
平地の重賞は、どの型でも、重賞の買い目（重賞特化予想の軸と相手の組から、組の期待値で選ぶ3連複と3連単。``StakesComboPick``）を別の行で足す。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations
from typing import Any

from 今週の予想.bet_group import BetGroup
from 今週の予想.bet_row import BetRow
from 今週の予想.bet_shapes import BetShapes
from 今週の予想.big_upset_pick import BigUpsetPick
from 今週の予想.combo_bargain import ComboBargain
from 今週の予想.corrected_win import corrected_values
from 今週の予想.danger_first import DangerFirst
from 今週の予想.huge_upset_pick import HUGE_UPSET, LONGSHOT_WORDS, THIRD_WORDS, HugeUpsetPick
from 今週の予想.longshot_odds import LONGSHOT_ODDS_WORDS
from 今週の予想.race_marks import RaceMarks
from 今週の予想.race_type import HIT, RaceType
from 今週の予想.stakes_combo_pick import StakesComboPick
from 今週の予想.type_skip import TypeSkip

#: ◎ の買い目を買う線（◎ = 期待値1位の馬の、直した1着の確率 × 単勝オッズ）。
TOP_VALUE_LINE = 1.20
#: ◎ の馬単で買う組の割安さの線（1.0 未満の組は、予想がオッズより来ないと見ている組）。
EXACTA_LINE = 1.0
#: ☆ の線: 大穴（単勝 20倍以上。``longshot_odds.LONGSHOT_ODDS``）で、期待値がこの値以上の馬。
STAR_VALUE_LINE = 1.10
#: 1点の金額（円）。当たりやすく回収率の高かった買い目ほど厚くする。◎ の単勝・複勝・馬単の1点・3連単の1点。
TOP_WIN_YEN, TOP_PLACE_YEN, TOP_EXACTA_YEN, TOP_TRIFECTA_YEN = 1000, 1000, 500, 100
#: ☆ の単勝・複勝・3連複の1点。
STAR_WIN_YEN, STAR_PLACE_YEN, STAR_TRIO_YEN = 300, 500, 300
#: 大荒れ・超荒れの買い目の1点（点数が多いので薄く）。
UPSET_YEN = 100
#: 重賞の買い目の1点（3連複・3連単）。3連複 5点と3連単 10点に同じ額ずつ配る。
STAKES_TRIO_YEN, STAKES_TRIFECTA_YEN = 200, 100
#: 券種の名前（払戻を引くときの名前）。
WIN, PLACE, EXACTA, TRIO, TRIFECTA = "単勝", "複勝", "馬単", "3連複", "3連単"
#: 的中狙いのレースで買い目を出さない理由。
HIT_REASON = "的中狙いのレースは、人気上位で決まる見込みで配当が見合わないので、買い目を出さない"
#: 的中狙いの重賞で、重賞の買い目だけを出すときに添える知らせ。
HIT_STAKES_NOTE = "的中狙いのレースなので、◎ と ☆ の買い目は出さない（重賞の買い目だけ）"
#: 型を判定できない理由が無いときの言い方と、当日の時点（予想の JSON の timing）。
NO_TYPE_REASON = "型を判定できない"
_RACE_DAY = "当日"
#: 買い方ごとの書き方をつなぐ字。
_PART_JOIN = " ／ "
#: 買い方の名前（通知の買い目の欄の見出し）。☆ の買い方をする大穴が ◎ 自身のレースは ``TOP_LONGSHOT_BETS``。
TOP_BETS, STAR_BETS, TOP_LONGSHOT_BETS = "◎ の買い目", "☆ の買い目", "◎ の大穴の買い目"
UPSET_BETS, HUGE_BETS, STAKES_BETS = "大荒れの買い目", "超荒れの買い目", "重賞の買い目"


@dataclass(frozen=True)
class TypeBets:
    """1レースの、型ごとの買い目。印（``RaceMarks``）からだけ組み、消 の馬は買わない。買わないレースは ``tickets`` が空で、``reason`` に理由。
    ``groups`` は買い方ごとの買い目（``BetGroup``。◎ の買い目・☆ の買い目・大荒れの買い目・超荒れの買い目・重賞の買い目の順。買うものだけ）。
    通知はこれを、買い方ごとの見出しと、券種と形ごとの1行で出す。``parts`` は同じものを買い方ごとの1文にした書き方（通知の記録と全頭の予想根拠）。

    - 的中狙い: 印の買い目を出さない（印の形で買うと、過去のどの期間でも回収率が 100% を割った）。平地の重賞なら、重賞の買い目だけを出す。
    - 期待値狙い・高配当狙い: ◎ の期待値が ``TOP_VALUE_LINE`` 以上なら、単勝 ◎・複勝 ◎・馬単 ◎→○▲△△・3連単 ◎→○▲△△→○▲△△注。
      馬単は、割安さ（``ComboBargain``）が ``EXACTA_LINE`` 以上の組だけ（割安さを出せないレースは全部）。
      ☆ がいれば、単勝 ☆・複勝 ☆・3連複 ☆−◎○▲ の2頭（3点）。☆ の買い方をする大穴が ◎ 自身（◎ の買い目を買わないレース）なら、
      単勝 ◎・複勝 ◎・3連複 ◎−○▲△ の2頭（3点）。
    - 大荒れ（高配当狙いで、3連複の荒れ具合が大荒れの見込みのレース）: ``BigUpsetPick`` が選んだ3連複の組（◎か○を含む印の組のうち、
      大穴の入る組）。``upset_tickets`` に分けて持つ。
    - 超荒れ（高配当狙いで、超荒れの見込みのレース）: ``HugeUpsetPick`` が選んだ組（3連複 穴−◎○▲−単勝 20〜100倍の大穴）。
      穴の馬と3連複の3頭目には印の無い馬も入る。``huge_tickets`` に分けて持ち、いちばん後ろに並べる。
    - 重賞の買い目（平地の重賞。どの型でも）: ``StakesComboPick`` が選んだ組（軸＝重賞特化予想の ◎ と、その相手だけの組のうち、組の期待値が
      線以上の3連複 5点と3連単 10点。消 の馬を含む組は買わない。両方無ければ重賞特化予想で3連複を最大1点）。重賞特化予想の順位の無い予想
      （前の版）は馬を絞らないので、印の無い馬も入る。``stakes_tickets`` に分けて持ち、超荒れの買い目のさらに後ろに並べる。
      見送りのロジックでは見送らない。買う組が無い重賞は、その理由を ``reason`` か ``skipped`` に添える。
      型を判定できない当日の重賞（直した1着の確率の材料がそろわないレース）でも、消 を決める材料（``StakesMaterials``）がそろっていれば、
      重賞の買い目だけは出す。そろっていなければ出さず、足りない材料を ``reason`` に書く。
      ``stakes_state`` は重賞の買い目の区分（買い目あり・候補なし・消で除外・重賞の材料不足。重賞でなければ空）で、その日の結果も同じ区分で数える。
    - 重賞でどちらの予想を出すか: 今までの予想の買い目（◎ の買い目・☆ の買い目・大荒れの買い目・超荒れの買い目）が1つでも出る重賞は、
      そちらを優先する（今までの印と買い目に、通常の重賞の買い目を足す。重賞特化予想の1点は足さない）。1つも出ない重賞は、印と買い目を
      重賞特化予想で出す（``stakes_led`` が真。印は ``StakesMarks``、買い目は重賞の買い目だけで、通常の組が無ければ重賞特化予想の3連複1点）。
      今までの予想の買い目が出ない理由は ``skipped``（買う組も無ければ ``reason``）に書く。重賞特化予想の順位の無い予想（前の版）は、前のまま。
    - 見送り（``TypeSkip``）: 展開のロジックに当たれば ◎ の買い目を、クラスのロジックに当たれば ◎ と ☆ の買い目を買わない。
      大荒れ・超荒れの買い目は見送らない。ほかの買い目が残るレースは、見送った買い目と理由と、大荒れ・超荒れの見込みなのにその買い目を
      買わない理由を ``skipped`` に持つ（通知の買い目のあとに添える）。
    1点の金額は、買い目ごとに決めた額（``TOP_WIN_YEN`` など）。線と金額の決め方と過去の成績は、設計書「買うレースと買い目を決める」08 の 2。

    例: ◎ が 5番・期待値 1.31、○▲△△ が 3・8・11・2、注 が 7・9 なら「単勝 5 1,000円 ／ 複勝 5 1,000円 ／ 馬単 1着流し 5 → 2・3・8・11 各 500円 ／
    3連単 … 各 100円（26点 6,000円。◎ の期待値 1.31）」。
    """

    tickets: tuple[tuple[str, str, int], ...]
    groups: tuple[BetGroup, ...] = ()
    reason: str = ""
    upset_tickets: tuple[tuple[str, str, int], ...] = ()
    huge_tickets: tuple[tuple[str, str, int], ...] = ()
    skipped: str = ""
    stakes_tickets: tuple[tuple[str, str, int], ...] = ()
    stakes_state: str = ""
    stakes_led: bool = False

    @classmethod
    def of(cls, forecast: dict[str, Any], race_type: RaceType, marks: RaceMarks, styles: Mapping[int, str] | None = None,
           danger: DangerFirst | None = None) -> TypeBets:
        """``danger`` は先に決めた 消（省くと ``marks.dangers`` を使う）。型を判定できず印も無いレースは ``marks`` に 消 が残らないので、
        重賞の買い目だけを出すときに、ここから 消 の馬を読む。"""
        dangers = danger.dangers if danger is not None else marks.dangers
        if not race_type.judged or marks.top is None:
            return cls._unjudged(forecast, race_type.reason or NO_TYPE_REASON, dangers)
        stakes = StakesComboPick.of(forecast, dangers)
        if race_type.kind == HIT:
            if _stakes_leads(forecast, stakes):
                return cls._led(stakes, _led_note(HIT_REASON, marks.top))
            stakes_parts = _stakes_parts(stakes)
            stakes_tickets = _tickets(stakes_parts)
            if not stakes_parts:
                return cls((), (), "。".join(word for word in (HIT_REASON, stakes.reason) if word), stakes_state=stakes.state)
            return cls(stakes_tickets, tuple(stakes_parts), "", skipped=HIT_STAKES_NOTE, stakes_tickets=stakes_tickets,
                       stakes_state=stakes.state)
        skip = TypeSkip.of(forecast, marks.top, styles)
        top_part = _top_part(forecast, marks) if marks.buys_top and marks.mates else None
        star_part = _star_part(forecast, marks) if marks.star is not None and len(marks.mates) >= 2 else None
        skipped = _skipped_words(top_part is not None, star_part is not None, skip, star_is_top=marks.star == marks.top)
        top_part = None if skip.top_reason else top_part
        star_part = None if skip.star_reason else star_part
        upset = BigUpsetPick.of(forecast, marks)
        upset_part = _upset_part(upset) if upset.combos else None
        huge = HugeUpsetPick.of(forecast, marks)
        huge_parts = _huge_parts(huge)
        usual = [part for part in (top_part, star_part, upset_part, *huge_parts) if part is not None]
        if not usual and _stakes_leads(forecast, stakes):
            why = "。".join(word for word in (skipped or _no_bet_reason(forecast, marks), upset.reason or huge.reason) if word)
            return cls._led(stakes, _led_note(why, marks.top))
        if usual:
            # 今までの予想の買い目が出る重賞は、そちらを優先する。重賞特化予想の1点は足さない（通常の重賞の買い目は、あれば出す）。
            stakes = StakesComboPick.of(forecast, dangers, special=False)
        stakes_parts = _stakes_parts(stakes)
        stakes_tickets = _tickets(stakes_parts)
        bought = [*usual, *stakes_parts]
        if not bought:
            return cls((), (), "。".join(word for word in (skipped or _no_bet_reason(forecast, marks), upset.reason or huge.reason, stakes.reason) if word),
                       stakes_state=stakes.state)
        left_out = "。".join(word for word in (skipped, upset.reason or huge.reason, stakes.reason) if word)
        return cls(_tickets(bought), tuple(bought), "", upset_part.tickets if upset_part is not None else (), _tickets(huge_parts), left_out,
                   stakes_tickets, stakes.state)

    @classmethod
    def _unjudged(cls, forecast: dict[str, Any], reason: str, dangers: tuple[int, ...]) -> TypeBets:
        """型を判定できないレースの買い目。当日の予想の平地の重賞で、消 を決める材料がそろっていれば、重賞の買い目だけを出す
        （型を判定できないという理由だけで、型と関係なく選ぶ重賞の買い目まで落とさない）。材料が足りなければ出さず、足りないものを理由に書く。
        当日でない予想（木曜・前日）と、重賞でないレースは、これまでどおり買い目なし。"""
        stakes = StakesComboPick.of(forecast, dangers)
        if not stakes.graded or forecast.get("timing") != _RACE_DAY:
            return cls((), (), reason)
        if _stakes_leads(forecast, stakes):
            return cls._led(stakes, _led_note(reason, None))
        parts = _stakes_parts(stakes)
        if not parts:
            return cls((), (), "。".join(word for word in (reason, stakes.reason) if word), stakes_state=stakes.state)
        tickets = _tickets(parts)
        return cls(tickets, tuple(parts), "", skipped=f"型を判定できない（{reason}）ので、◎ と ☆ の買い目は出さない（重賞の買い目だけ）",
                   stakes_tickets=tickets, stakes_state=stakes.state)

    @classmethod
    def _led(cls, stakes: StakesComboPick, note: str) -> TypeBets:
        """今までの予想の買い目が出ない重賞の買い目: 重賞の買い目（通常の組。無ければ重賞特化予想の3連複1点）だけ。
        ``note`` は、今までの予想の買い目が出ない理由と、印と買い目を重賞特化予想で出す知らせ。買う組が無ければ、その理由も足す。"""
        parts = _stakes_parts(stakes)
        if not parts:
            return cls((), (), "。".join(word for word in (note, stakes.reason) if word), stakes_state=stakes.state, stakes_led=True)
        tickets = _tickets(parts)
        return cls(tickets, tuple(parts), "", skipped=note, stakes_tickets=tickets, stakes_state=stakes.state, stakes_led=True)

    @property
    def yen(self) -> int:
        return sum(yen for _, _, yen in self.tickets)

    @property
    def usual_bought(self) -> bool:
        """今までの予想の買い目（◎ の買い目・☆ の買い目・大荒れの買い目・超荒れの買い目）を買うか。"""
        return len(self.tickets) > len(self.stakes_tickets)

    @property
    def type_bought(self) -> bool:
        """◎ か ☆ の買い目（大荒れ・超荒れ・重賞の買い目のほかの買い目）を買うか。"""
        return len(self.tickets) > len(self.upset_tickets) + len(self.huge_tickets) + len(self.stakes_tickets)

    @property
    def mark_tickets(self) -> tuple[tuple[str, str, int], ...]:
        """印から組んだ点（超荒れの買い目と重賞の買い目のほかの点。超荒れの買い目は穴の馬と印の有無を問わない大穴を使い、重賞の買い目は
        重賞特化予想の軸と相手の組から選ぶので、どちらも今までの印の無い馬が入る）。"""
        return self.tickets[:len(self.tickets) - len(self.huge_tickets) - len(self.stakes_tickets)]

    @property
    def parts(self) -> tuple[str, ...]:
        """買い方ごとの1文の書き方（``BetGroup.text``）。買わなければ空。"""
        return tuple(group.text() for group in self.groups)

    @property
    def shown(self) -> str:
        """買い方ごとの1文の書き方を、1行につないだもの。買わなければ空。"""
        return _PART_JOIN.join(self.parts)

    def line(self) -> str:
        """通知の1行（例 ``買い目（合計 6,000円）: 単勝 5 1,000円 ／ …``）。買わなければ「買い目: なし（理由）」。"""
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

    def graded_stakes(self) -> list[tuple[str, str, int]]:
        """重賞の買い目だけの、精算に使う並び。買わなければ空。"""
        return list(self.stakes_tickets)


def _top_part(forecast: dict[str, Any], marks: RaceMarks) -> BetGroup:
    """◎ の買い目: 単勝 ◎・複勝 ◎・馬単 ◎→○▲△△ のうち割安でない組を除いたもの・3連単 ◎→○▲△△→○▲△△注（2着と3着は別の馬）。"""
    top = marks.top
    exactas = _exacta_mates(forecast, marks)
    thirds = (*marks.mates, *marks.notes)
    trifectas = [(top, second, third) for second in marks.mates for third in thirds if second != third]
    tickets = ((WIN, f"{top:02d}", TOP_WIN_YEN), (PLACE, f"{top:02d}", TOP_PLACE_YEN),
               *((EXACTA, _code(top, mate), TOP_EXACTA_YEN) for mate in exactas),
               *((TRIFECTA, _code(*combo), TOP_TRIFECTA_YEN) for combo in trifectas))
    rows = (*_rows(WIN, [str(top)], TOP_WIN_YEN), *_rows(PLACE, [str(top)], TOP_PLACE_YEN),
            *_rows(EXACTA, [f"{top}→{mate}" for mate in exactas], TOP_EXACTA_YEN),
            *_rows(TRIFECTA, ["→".join(str(number) for number in combo) for combo in trifectas], TOP_TRIFECTA_YEN))
    cut = [mate for mate in marks.mates if mate not in exactas]
    note = f"。馬単の {'・'.join(f'{top}→{mate}' for mate in cut)} は割安でないので除く" if cut else ""
    return BetGroup(TOP_BETS, tickets, rows, f"◎ の期待値 {corrected_values(forecast)[top]:.2f}{note}")


def _exacta_mates(forecast: dict[str, Any], marks: RaceMarks) -> tuple[int, ...]:
    """◎ の馬単で2着に置く馬: ○▲△△ のうち、◎→相手 の割安さが ``EXACTA_LINE`` 以上の馬。割安さを出せないレースは ○▲△△ の全部。"""
    bargain = ComboBargain.of(forecast, marks.dangers)
    if bargain is None:
        return tuple(marks.mates)
    return tuple(mate for mate in marks.mates if bargain.ordered_ratio((marks.top, mate)) >= EXACTA_LINE)


def _star_part(forecast: dict[str, Any], marks: RaceMarks) -> BetGroup:
    """☆ の買い目: 単勝 ☆・複勝 ☆ と、3連複 ☆−◎○▲ の2頭（☆ と、◎○▲ のうち2頭の組。3点）。☆ の買い方をする大穴が ◎ 自身なら、相手は ○▲△。"""
    star = marks.star
    trio = tuple(marks.mates[:3]) if star == marks.top else (marks.top, *marks.mates[:2])
    combos = [tuple(sorted((star, first, second))) for first, second in combinations(trio, 2)]
    tickets = ((WIN, f"{star:02d}", STAR_WIN_YEN), (PLACE, f"{star:02d}", STAR_PLACE_YEN),
               *((TRIO, _code(*combo), STAR_TRIO_YEN) for combo in combos))
    rows = (*_rows(WIN, [str(star)], STAR_WIN_YEN), *_rows(PLACE, [str(star)], STAR_PLACE_YEN),
            *_rows(TRIO, ["-".join(str(number) for number in combo) for combo in combos], STAR_TRIO_YEN))
    name, mark = (TOP_LONGSHOT_BETS, "◎") if star == marks.top else (STAR_BETS, "☆")
    return BetGroup(name, tickets, rows, f"{mark} の期待値 {corrected_values(forecast).get(star, 0.0):.2f}")


def _upset_part(pick: BigUpsetPick) -> BetGroup:
    """大荒れの買い目: 選んだ3連複の組を各 ``UPSET_YEN`` 円。"""
    tickets = tuple((pick.ticket_type, _code(*combo), UPSET_YEN) for combo in pick.combos)
    rows = _rows(pick.ticket_type, ["-".join(str(number) for number in combo) for combo in pick.combos], UPSET_YEN)
    return BetGroup(UPSET_BETS, tickets, rows, pick.why)


def _huge_parts(pick: HugeUpsetPick) -> list[BetGroup]:
    """超荒れの買い目: 3連複 穴−◎○▲−大穴（単勝 20〜100倍）を各 ``UPSET_YEN`` 円の1行。買わなければ空。"""
    if not pick.found:
        return []
    longshots = "・".join(str(number) for number in pick.longshots)
    why = f"3連複は{HUGE_UPSET}の見込み。穴 {longshots}（{LONGSHOT_WORDS}）− ◎○▲ − {THIRD_WORDS}"
    tickets = tuple((TRIO, _code(*combo), UPSET_YEN) for combo in pick.trios)
    rows = _rows(TRIO, ["-".join(str(number) for number in combo) for combo in pick.trios], UPSET_YEN)
    return [BetGroup(HUGE_BETS, tickets, rows, why)]


def _stakes_parts(pick: StakesComboPick) -> list[BetGroup]:
    """重賞の買い目: 3連複を各 ``STAKES_TRIO_YEN`` 円、3連単を各 ``STAKES_TRIFECTA_YEN`` 円の、それぞれ1行。"""
    parts = []
    for ticket_type, yen in ((TRIO, STAKES_TRIO_YEN), (TRIFECTA, STAKES_TRIFECTA_YEN)):
        chosen = pick.of_type(ticket_type)
        if not chosen:
            continue
        tickets = tuple((ticket_type, str(ticket["combo"]), yen) for ticket in chosen)
        values = [float(ticket["value"]) for ticket in chosen]
        spread = f"{min(values):.2f}" if len(values) == 1 else f"{min(values):.2f}〜{max(values):.2f}"
        rows = _rows(ticket_type, [str(ticket["label"]) for ticket in chosen], yen)
        why = f"重賞特化予想で1点。組の期待値 {spread}（通常の条件未満）" if pick.special else f"{_axis_words(pick)}組の期待値 {spread}"
        parts.append(BetGroup(STAKES_BETS, tickets, rows, f"{STAKES_BETS}。{why}"))
    return parts


def _axis_words(pick: StakesComboPick) -> str:
    """重賞の買い目の理由の頭に添える、軸と相手（例 ``軸 4 − 相手 1・7・2・5・9・3 の組。``）。軸を決めない予想（前の版）は空。"""
    if pick.axis is None:
        return ""
    return f"軸 {pick.axis} − 相手 {'・'.join(str(number) for number in pick.mates)} の組。"


def _stakes_leads(forecast: dict[str, Any], stakes: StakesComboPick) -> bool:
    """今までの予想の買い目が出ないときに、印と買い目を重賞特化予想で出せるか: 当日の平地の重賞で、重賞特化予想の順位があり、
    消 を決める材料がそろっている予想。順位の無い予想（前の版）は、今までの印と重賞の買い目のまま。"""
    return (stakes.graded and not stakes.lacks_materials and forecast.get("timing") == _RACE_DAY
            and bool(forecast.get("stakes_forecast")))


def _led_note(why: str, top: int | None) -> str:
    """印と買い目を重賞特化予想で出す知らせ。``why`` は今までの予想の買い目が出ない理由、``top`` は今までの予想の ◎（印を付けられなければ None）。
    通知の印は重賞特化予想の印に替わるので、理由の中の ◎ がどの馬かを先に言う。"""
    usual = f"今までの予想（◎ は {top}）" if top is not None else "今までの予想"
    return f"{usual}の買い目は出ない（{why}）ので、印と買い目は重賞特化予想で出す"


def _skipped_words(top_ready: bool, star_ready: bool, skip: TypeSkip, *, star_is_top: bool = False) -> str:
    """見送りのロジックで買わなかった買い目と理由（例 ``◎ の買い目は見送り（…）``）。見送った買い目が無ければ空。
    ``star_is_top`` は、☆ の買い方をする大穴が ◎ 自身か（☆ の印の無いレースなので、「☆ の買い目」と言わない）。"""
    top = skip.top_reason if top_ready else ""
    star = skip.star_reason if star_ready else ""
    if top and top == star:
        return f"◎ と ☆ の買い目は見送り（{top}）"
    star_name = "◎ の大穴の買い目（単勝・複勝と3連複）" if star_is_top else "☆ の買い目"
    return "。".join(f"{name}は見送り（{reason}）" for name, reason in (("◎ の買い目", top), (star_name, star)) if reason)


def _no_bet_reason(forecast: dict[str, Any], marks: RaceMarks) -> str:
    """期待値狙い・高配当狙いで、◎ の買い目も ☆ の買い目も出なかった理由。"""
    value = corrected_values(forecast).get(marks.top)
    top = (f"◎ {marks.top} の期待値 {value:.2f}。{TOP_VALUE_LINE:.2f} 以上で ◎ の買い目を買う" if value is not None
           else "◎ の期待値を出せない（単勝オッズか直した1着の確率が無い）")
    return f"{top}。☆（{LONGSHOT_ODDS_WORDS}で期待値 {STAR_VALUE_LINE:.2f} 以上の馬）もいない"


def _rows(ticket_type: str, labels: list[str], yen: int) -> tuple[BetRow, ...]:
    """1つの券種の組（1点ごとの書き方）を、形ごとの行にする（``BetShapes``。1点 ``yen`` 円）。"""
    return tuple(BetRow(ticket_type, shape.text, shape.points, yen) for shape in BetShapes().of(labels))


def _tickets(groups: list[BetGroup]) -> tuple[tuple[str, str, int], ...]:
    """買い方の並びの、精算に使う点をつないだもの。"""
    return tuple(ticket for group in groups for ticket in group.tickets)


def _code(*numbers: int) -> str:
    """組番（馬番を2桁ずつつないだもの。着順のある券種は着順の順）。"""
    return "".join(f"{number:02d}" for number in numbers)
