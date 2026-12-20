"""1レースの、レースの型・型ごとの印・型ごとの買い目を1つにまとめる（発走前の通知とその日の結果が同じ判定を使うため）。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from yosou.review import names

from 今週の予想.danger_first import DangerFirst
from 今週の予想.race_type import SKIP, RaceType
from 今週の予想.stakes_forecast import sign_failure, stakes_note
from 今週の予想.stakes_marks import StakesMarks
from 今週の予想.ticket_rules import is_graded
from 今週の予想.type_bets import TypeBets
from 今週の予想.type_marks import TypeMarks
from 今週の予想.unrated_guard import UnratedGuard

#: ◎ の印。
_TOP_MARK = "◎"
#: 今までの予想の買い目が出る重賞で、重賞特化予想の上位の前に添える知らせ。
_USUAL_FIRST = "今までの予想の買い目が出る重賞なので、印と買い目は今までの予想を優先する"


@dataclass(frozen=True)
class TypedForecast:
    """発走前の通知（``RaceMessage``）とその日の結果（``RaceResult``）が、同じ判定を使うための入口。

    流れは、消 を決める（``DangerFirst``。AI が消した馬を独自ロジックで確かめる）→ 残りの馬で確率を出し直して型を決める（``RaceType``）→
    印を付ける（``TypeMarks``）→ 印から買い目を組む（``TypeBets``）→ 展開・クラスのロジックで見送る（``TypeSkip``）。
    先に 消 にした馬は、印にも買い目にも入らない。評価できない馬（``unrated_numbers``）も、印にも買い目にも入らない
    （出す直前に ``UnratedGuard`` で確かめ、入っていれば ``ValueError``）。
    ``marks`` は 馬番 → 印（◎○▲△△☆注消。印を付けられないレースは空で、前からの印をそのまま使う）。``top_reason`` は ◎ にした理由、
    ``reasons`` は 馬番 → その印を付けた理由（◎・☆・注・消 の馬だけ）。

    平地の重賞（``graded``）は、今までの予想の買い目（◎ の買い目・☆ の買い目・大荒れの買い目・超荒れの買い目）が出るかどうかで、出す予想を分ける。
    出る重賞は今までの予想を優先し、今までの印と買い目に、通常の重賞の買い目を足す（``stakes_note`` に、重賞特化予想の上位を添える）。
    出ない重賞は、印と買い目を重賞特化予想で出す（``stakes_led`` が真。印は ``StakesMarks``、買い目は重賞の買い目）。
    """

    race_type: RaceType
    marks: dict[int, str]
    top_reason: str
    bets: TypeBets
    reasons: dict[int, str] = field(default_factory=dict)
    stakes_note: str = ""
    graded: bool = False
    stakes_led: bool = False

    @classmethod
    def of(cls, forecast: dict[str, Any], styles: Mapping[int, str] | None = None, redistribute: bool = True) -> TypedForecast:
        """``styles`` は 馬番 → 推定脚質。予想の JSON に推定脚質が残っていない予想（前の版）で、展開の見送りを判定するときだけ使う。
        ``redistribute`` を偽にすると、型を決めるときに 消 の馬の確率を残りの馬に配らない（候補案の記録用。通知はいつも真）。"""
        danger = DangerFirst.of(forecast)
        race_type = RaceType.of(forecast, danger, redistribute)
        marks = TypeMarks().of(forecast, race_type, danger, styles)
        bets = TypeBets.of(forecast, race_type, marks, styles, danger)
        if bets.stakes_led:
            # 順位の馬が全部 消 か評価できない馬なら印を付けられないので、今までの印のままにする。
            led = StakesMarks().of(forecast, danger)
            marks = led if led.top is not None else marks
        UnratedGuard().check(forecast, marks.as_dict(), bets.tickets)
        return cls(race_type, marks.as_dict(), marks.top_reason, bets, marks.reasons, _stakes_words(forecast, bets),
                   is_graded(forecast.get("header")), bets.stakes_led)

    @property
    def decided(self) -> bool:
        """型を判定できなくても、当日の平地重賞なら勝負の区分と買い目の判断を表示する。"""
        return self.race_type.judged or bool(self.bets.stakes_state)

    @property
    def top(self) -> int | None:
        """◎ の馬番（印が無ければ None）。"""
        return next((number for number, mark in self.marks.items() if mark == _TOP_MARK), None)

    @property
    def aim(self) -> str:
        """中央の平地重賞は常に勝負。ほかは買い目があれば型、無ければ見送り、型を判定できなければ空。"""
        if self.graded:
            return names.MATCH
        if not self.race_type.judged:
            return ""
        return self.race_type.aim if self.bets.tickets else SKIP

    def type_line(self) -> str:
        """通知の型の1行。重賞の勝負と、実際に買い目があるかを区別する。"""
        if self.graded and not self.decided:
            return "勝負（重賞。型と買い目は当日の予想で決める）"
        return self.race_type.text(bool(self.bets.tickets), graded=self.graded)

    def bet_note(self) -> str:
        """買い目に添える1行: 見送りのロジックで買わなかった買い目と理由・大荒れ（超荒れ）の見込みなのにその買い目を買わない理由と、
        買い目に印の無い馬が入っているレースの知らせ（無ければ空）。
        買い目は印からだけ組むので、印の無い馬はふつう入らない（入っていたら隠さずに知らせる）。
        超荒れの買い目は、穴の馬と、印の有無を問わない大穴を使う決まりなので数えない（``TypeBets.mark_tickets``）。"""
        unmarked = sorted(_horses(self.bets.mark_tickets) - set(self.marks))
        notes = [f"※ {note}" for note in (self.stakes_note, self.bets.skipped) if note]
        if unmarked:
            notes.append(f"※ 買い目に、印の無い {'・'.join(str(number) for number in unmarked)} が入っている")
        return " ".join(notes)

    def stakes(self) -> list[tuple[str, str, int]]:
        """通知に出した買い目の、精算に使う並び。"""
        return self.bets.stakes()


def _stakes_words(forecast: dict[str, Any], bets: TypeBets) -> str:
    """当日の平地の重賞で、今までの印のまま出すレースに添える1行（重賞特化予想の上位）。今までの予想の買い目が出る重賞は、そちらを優先したことも言う。
    印を重賞特化予想で出すレースは、印がその順位なので添えない（知らせは ``TypeBets`` が買い目の側に書く）。
    ただし、重賞の型の補正が失敗していれば、そのことだけを添える。"""
    if bets.stakes_led:
        # 印を重賞特化予想で出すレースでも、重賞の型の補正の失敗は隠さない。
        return sign_failure(forecast)
    if not bets.stakes_state:
        return ""
    note = stakes_note(forecast)
    return f"{_USUAL_FIRST}。{note}" if note and bets.usual_bought else note


def _horses(tickets: tuple[tuple[str, str, int], ...]) -> set[int]:
    """買う点に入っている馬番の全部。"""
    return {int(combo[index:index + 2]) for _, combo, _ in tickets for index in range(0, len(combo), 2)}
