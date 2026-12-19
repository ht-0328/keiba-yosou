"""平地の重賞の買い目: 軸（重賞特化予想の ◎）とその相手だけの組のうち、組の期待値が線以上の組を、期待値の高い順に点数まで選ぶ。"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any

from 今週の予想.corrected_win import corrected_shares
from 今週の予想.stakes_forecast import marked_order, sign_dangers
from 今週の予想.stakes_materials import StakesMaterials
from 今週の予想.ticket_rules import STAKES_ODDS_CAP, STAKES_POINTS, STAKES_TRIO_LABEL, STAKES_TRIO_MIN_PROBABILITY, STAKES_VALUE_LINE, is_graded
from 今週の予想.top3_view import priced_horses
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
    オッズと組の確率の条件に合う組を作ったもの）から、外した組と、消 の馬（``dangers``）を含む組と、
    組の期待値が ``STAKES_VALUE_LINE`` に届かない組（前の版の予想には線が無い）と、評価できない馬（``unrated_numbers``）を含む組を除き、
    買い方ごとに組の期待値の高い順に点数（3連複 5点・3連単 10点）まで選ぶ。型（的中狙い・高配当狙い・期待値狙い）には依らない。
    重賞特化予想の順位のある当日の予想では、先に軸（順位1位の ◎。``axis``）とその相手（順位 2〜7位の ○▲△△注注。``mates``）を決め、
    軸を含み、ほかの馬が全部相手の組だけを候補にする（期待値だけで組を選ばない。利用者の指定）。消 の馬は軸にも相手にもならないので、
    消 の馬を含む組は、はじめから候補に入らない。順位の無い予想（前の版）は、馬を絞らない。
    重賞の型で順位を作った重賞（``StakesSignForecast``）は、軸と相手をその順位で決め、消 は型の 消 を使う（``sign_dangers``）。
    今までの予想の買い目が出る重賞では、今までの印で 消 の馬を含む組も飛ばす。
    両券種で残らなければ当日の重賞特化予想で3連複を1点だけ選ぶ（今までの予想の買い目が出る重賞では選ばない。``of`` の ``special``）。
    保存済みの旧版には適用しない。
    ``state`` は重賞の買い目の区分（買い目あり・候補なし・消で除外・重賞の材料不足。重賞でなければ空）。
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
    lacks_materials: bool = False
    axis: int | None = None
    mates: tuple[int, ...] = ()

    @classmethod
    def of(cls, forecast: dict[str, Any], dangers: Collection[int] = (), special: bool = True) -> StakesComboPick:
        """``special`` を偽にすると、通常の買い目が残らなくても重賞特化予想の1点を選ばない
        （今までの予想の買い目が出る重賞。重賞特化予想の印と買い目は、今までの予想の買い目が出ない重賞だけで出す）。"""
        if not is_graded(forecast.get("header")):
            return cls(False)
        # 重賞の型で順位を作った重賞は、型の 消 を使う。今までの予想の買い目が出る重賞（``special`` が偽）は、印が今までの印なので、
        # 今までの印で 消 の馬を含む組も買わない（印で消した馬を買い目に入れない）。
        dangers = (*sign_dangers(forecast, dangers), *(() if special else dangers))
        # 旧版の型を判定済みの予想は、保存した買い目をそのまま再現する。
        if forecast.get("timing") == "当日" and ("stakes_forecast" in forecast or len(corrected_shares(forecast, tuple(dangers))) < 2):
            lack = StakesMaterials().lack(forecast)
            if lack:
                return cls(True, reason=f"重賞の買い目は、消 を決める材料が足りないので出さない（{lack}）", lacks_materials=True)
        stakes = [ticket for ticket in forecast.get("tickets") or () if ticket.get("rule") in STAKES_POINTS]
        unrated = unrated_numbers(forecast)
        usable = [ticket for ticket in stakes if not ticket.get("dropped")
                  and isinstance(ticket.get("value"), (int, float)) and ticket["value"] > 0
                  and isinstance(ticket.get("odds"), (int, float)) and 0 < ticket["odds"] <= STAKES_ODDS_CAP
                  and not unrated & {int(number) for number in ticket["horses"]}]
        candidates = [ticket for ticket in usable if ticket["value"] >= STAKES_VALUE_LINE]
        doubted = {int(number) for number in dangers}
        ranked = forecast.get("timing") == "当日" and "stakes_forecast" in forecast
        order = marked_order(forecast, {*doubted, *unrated}) if ranked else []
        axis, mates = (order[0], tuple(order[1:])) if order else (None, ())
        if axis is not None:
            usable = [ticket for ticket in usable if _from_marks(ticket, order)]
            candidates = [ticket for ticket in candidates if _from_marks(ticket, order)]
        filled = [_fill([ticket for ticket in candidates if ticket["rule"] == label], points, doubted) for label, points in STAKES_POINTS.items()]
        chosen = tuple(ticket for picked, _ in filled for ticket in picked)
        passed = tuple(ticket for _, skipped in filled for ticket in skipped)
        if chosen:
            return cls(True, chosen, "", passed, axis=axis, mates=mates)
        if special and ranked:
            trio = _special_trio(forecast, usable, doubted)
            if trio:
                return cls(True, (trio,), "", passed, axis=axis, mates=mates)
            if not passed and not any(ticket.get("dropped") == DANGER_DROPPED for ticket in stakes):
                return cls(True, reason="重賞特化予想でも、消・評価不能を除くとオッズと組の確率の条件を満たす3連複がない", axis=axis, mates=mates)
        if axis is not None and passed:
            return cls(True, (), ONLY_DANGERS, passed, axis=axis, mates=mates)
        if axis is not None:
            return cls(True, (), no_axis_candidates(axis, mates), passed, axis=axis, mates=mates)
        only_dangers = bool(passed) or any(ticket.get("dropped") == DANGER_DROPPED for ticket in stakes)
        return cls(True, (), ONLY_DANGERS if only_dangers else NO_CANDIDATES, passed)

    @property
    def special(self) -> bool:
        """通常の重賞の買い目がなく、重賞特化予想で1点を選んだか。"""
        return bool(self.tickets) and self.tickets[0]["value"] < STAKES_VALUE_LINE

    @property
    def state(self) -> str:
        """重賞の買い目の区分: 買う組があれば ``BOUGHT``、線以上の組が 消 の馬を含む組しか無ければ ``DANGER_STATE``、
        線以上の組が無ければ ``NO_CANDIDATE_STATE``。重賞でなければ空。"""
        if not self.graded:
            return ""
        if self.lacks_materials:
            return LACK_STATE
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


def no_axis_candidates(axis: int, mates: tuple[int, ...]) -> str:
    """軸と相手の組に、買う組が無い理由。"""
    return (f"重賞の買い目は、軸 {axis} と相手 {'・'.join(str(number) for number in mates)} の組に、"
            f"組の期待値 {STAKES_VALUE_LINE:.2f} 以上の3連複・3連単が無いので出さない")


def _from_marks(ticket: dict[str, Any], order: list[int]) -> bool:
    """軸（``order`` の先頭）を含み、ほかの馬が全部その相手（``order`` の続き）の組か。"""
    horses = {int(number) for number in ticket["horses"]}
    return order[0] in horses and horses <= set(order)


def _special_trio(forecast: dict[str, Any], usable: list[dict[str, Any]], dangers: set[int]) -> dict[str, Any] | None:
    """単複のオッズがある3頭の専用点の合計順。同点なら組の確率、さらに同じなら組番の順。``usable`` は、軸とその相手だけの組。"""
    eligible = priced_horses(forecast).keys() - dangers
    scores = {row["horse_no"]: row["score"] for row in forecast["stakes_forecast"] if row["horse_no"] in eligible}
    trios = [ticket for ticket in usable if ticket["rule"] == STAKES_TRIO_LABEL
             and (ticket.get("probability") or 0) >= STAKES_TRIO_MIN_PROBABILITY
             and len(set(ticket["horses"])) == 3 and set(ticket["horses"]) <= scores.keys()]
    return min(trios, key=lambda t: (-sum(scores[n] for n in t["horses"]), -t["probability"], t["combo"]), default=None)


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
