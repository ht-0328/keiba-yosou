"""平地の重賞の買い目: 候補から、消 の馬を含む組を除いて、組の期待値の高い順に点数まで選ぶ。"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any

from 今週の予想.ticket_rules import GRADED_CLASSES, STAKES_POINTS, STAKES_VALUE_LINE
from 今週の予想.unrated_numbers import unrated_numbers

#: 買う組が無い理由。
NO_CANDIDATES = f"重賞の買い目は、組の期待値 {STAKES_VALUE_LINE:.2f} 以上の3連複・3連単が無いので出さない"
ONLY_DANGERS = f"重賞の買い目は、組の期待値 {STAKES_VALUE_LINE:.2f} 以上の組が 消 の馬を含む組しか無いので出さない"
#: 消 の馬を含むので買わなかった組に付ける、外した理由。
DANGER_DROPPED = "消 の馬を含む"
#: 重賞の買い目の区分（その日の結果でも同じ区分で数える）。重賞でないレースは空。
BOUGHT, NO_CANDIDATE_STATE, DANGER_STATE, LACK_STATE = "買い目あり", "候補なし", "消で除外", "重賞の材料不足"


@dataclass(frozen=True)
class StakesComboPick:
    """平地の重賞（G1・G2・G3）の当日の予想で買う、重賞の買い目（設計書「買うレースと買い目を決める」08 の 2）。

    予想の買い目（``tickets``）のうち、重賞の買い目の候補（買い方の名前が ``STAKES_POINTS`` の鍵。``ForecastTickets`` が、
    組の期待値が線以上の組を期待値の高い順に多めに作ったもの）から、外した組と、消 の馬（``dangers``）を含む組と、
    組の期待値が ``STAKES_VALUE_LINE`` に届かない組（前の版の予想には線が無い）と、評価できない馬（``unrated_numbers``）を含む組を除き、
    買い方ごとに組の期待値の高い順に点数（3連複 5点・3連単 10点）まで選ぶ。型（的中狙い・高配当狙い・期待値狙い）には依らない。
    ``state`` は重賞の買い目の区分（買い目あり・候補なし・消で除外。重賞でなければ空）。
    ``graded`` は平地の重賞か、``tickets`` は選んだ買い目（予想の買い目1点の辞書。3連複・3連単の順で、それぞれ期待値の高い順）、
    ``passed`` は、消 の馬を含むので飛ばした組（選んだ組より期待値の高いものだけ）、
    ``reason`` は、重賞なのに買う組が無い理由（買う組があるか重賞でなければ空）。

    予想の結果には、``kept`` で、選んだ組と飛ばした組（外した理由 ``DANGER_DROPPED`` を付ける）だけを残す。残した予想から読み直しても、
    同じ組を選ぶ（発走前の通知・買う計画・その日の結果は、残した予想から読み直す）。

    例: 候補の3連複が期待値 1.6・1.4・1.3・1.2・1.1・1.05 の6点で、1.4 の組に 消 の馬が入っていれば、残りの5点を買う。
    """

    graded: bool
    tickets: tuple[dict[str, Any], ...] = ()
    reason: str = ""
    passed: tuple[dict[str, Any], ...] = ()

    @classmethod
    def of(cls, forecast: dict[str, Any], dangers: Collection[int] = ()) -> StakesComboPick:
        if str((forecast.get("header") or {}).get("クラス", "")) not in GRADED_CLASSES:
            return cls(False)
        stakes = [ticket for ticket in forecast.get("tickets") or () if ticket.get("rule") in STAKES_POINTS]
        unrated = unrated_numbers(forecast)
        candidates = [ticket for ticket in stakes if not ticket.get("dropped")
                      and isinstance(ticket.get("value"), (int, float)) and ticket["value"] >= STAKES_VALUE_LINE
                      and not unrated & {int(number) for number in ticket["horses"]}]
        doubted = {int(number) for number in dangers}
        filled = [_fill([ticket for ticket in candidates if ticket["rule"] == label], points, doubted) for label, points in STAKES_POINTS.items()]
        chosen = tuple(ticket for picked, _ in filled for ticket in picked)
        passed = tuple(ticket for _, skipped in filled for ticket in skipped)
        if chosen:
            return cls(True, chosen, "", passed)
        only_dangers = bool(passed) or any(ticket.get("dropped") == DANGER_DROPPED for ticket in stakes)
        return cls(True, (), ONLY_DANGERS if only_dangers else NO_CANDIDATES, passed)

    @property
    def state(self) -> str:
        """重賞の買い目の区分: 買う組があれば ``BOUGHT``、線以上の組が 消 の馬を含む組しか無ければ ``DANGER_STATE``、
        線以上の組が無ければ ``NO_CANDIDATE_STATE``。重賞でなければ空。"""
        if not self.graded:
            return ""
        if self.tickets:
            return BOUGHT
        return DANGER_STATE if self.reason == ONLY_DANGERS else NO_CANDIDATE_STATE

    def of_type(self, ticket_type: str) -> tuple[dict[str, Any], ...]:
        """選んだ買い目のうち、1つの券種（券種の名前。例 ``3連複``）のもの。"""
        return tuple(ticket for ticket in self.tickets if ticket["ticket_type"] == ticket_type)

    def kept(self, tickets: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        """予想の結果に残す買い目。重賞の買い目の候補は、選んだ組と、消 の馬を含むので飛ばした組（外した理由を付ける）と、
        はじめから外してあった組だけを残す（買わない候補は残さない）。ほかの買い方の買い目は、そのまま。並びは変えない。"""
        chosen = {_key(ticket) for ticket in self.tickets}
        passed = {_key(ticket) for ticket in self.passed}
        found: list[dict[str, Any]] = []
        for ticket in tickets:
            if ticket.get("rule") not in STAKES_POINTS or ticket.get("dropped") or _key(ticket) in chosen:
                found.append(ticket)
            elif _key(ticket) in passed:
                found.append({**ticket, "dropped": DANGER_DROPPED})
        return found


def _key(ticket: dict[str, Any]) -> tuple[str, str]:
    """買い目1点を見分ける鍵（買い方の名前と組番）。"""
    return str(ticket["rule"]), str(ticket["combo"])

def _fill(candidates: list[dict[str, Any]], points: int, doubted: set[int]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """1つの買い方の候補を組の期待値の高い順に見て、消 の馬を含む組を飛ばしながら点数まで選ぶ。返すのは（選んだ組, 飛ばした組）。"""
    chosen: list[dict[str, Any]] = []
    passed: list[dict[str, Any]] = []
    for ticket in sorted(candidates, key=lambda ticket: -ticket["value"]):
        if len(chosen) == points:
            break
        (passed if doubted & {int(number) for number in ticket["horses"]} else chosen).append(ticket)
    return chosen, passed
