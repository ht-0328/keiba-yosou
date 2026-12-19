"""1レースの予想と結果を突き合わせた1行。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from 今週の予想.high_payout_summary import HighPayoutSummary
from 今週の予想.logic_forecast import LogicForecast
from 今週の予想.mark_return import MarkReturn
from 今週の予想.public_rule import PublicRule
from 今週の予想.recommended_wide import RecommendedWide
from 今週の予想.typed_decision import HUGE_GROUP, STAKES_GROUP, UPSET_GROUP, TypedDecision
from 今週の予想.typed_forecast import TypedForecast

from その日の結果.day_payouts import DayPayouts

#: 買う計画の複勝の券種。
_PLACE = "複勝"
#: 消 の印と、印の無い馬の字。
_DANGER_MARK = "消"
_NO_MARK = "－"
#: 着順を持つ頭数（1〜3着）。
_PLACES = 3


@dataclass(frozen=True)
class Settled:
    """買った金額と戻った金額。``unknown`` は払戻を読めなかった券種（知らない名前の券種）の金額。"""

    stake: int = 0
    back: int = 0
    unknown: int = 0

    def text(self) -> str:
        if not self.stake:
            return "買わない"
        note = f"（うち {self.unknown:,}円は払戻を読めない券種）" if self.unknown else ""
        return f"{self.stake:,}円 → {self.back:,}円{note}"


class RaceResult:
    """予想の JSON（印・買う計画・印の買い目）と、通知した判断（``decision``）と、その日の着順・払戻から、1レースの結果を作る。

    型・型ごとの印・型ごとの買い目（``typed`` で始まるもの）は、``decision``（``TypedDecision``）を精算する。発走前の通知が投稿のときに
    保存した判断（``発走前の通知.NoticeRecord``）を渡せば、通知した内容のまま精算できる（保存した予想を、今の決まりで判定し直さない）。
    通知の記録が無いレースは ``decision`` に None を渡す（``decided`` が偽。型は空・買い目は買わない扱いで、合計に入れない）。
    ``rejudged``・``rejudge`` は、今の決まりで判定し直した判断で精算する結果を作る（当時の通知の内容とは限らないので、試算として分けて出す）。

    - ``race_type``・``typed``・``typed_of``・``typed_upset``・``typed_huge``・``typed_stakes``・``typed_marks_line``・``typed_top_finish``: レースの型（``RaceType``）と、
      型ごとの買い目（``TypeBets``。発走前の通知に出す買い目）の精算（全部と、券種ごとと、大荒れの買い目だけと、超荒れの買い目だけと、重賞の買い目だけ）と、
      型ごとの印（``TypeMarks``）の1行と ◎ の着順。
    - ``typed_top3``・``typed_marks_missed``・``typed_danger_counts``: 1〜3着の馬番と型ごとの印、買って外れたのに1〜3着が全部印の馬だったか、
      消 の頭数とそのうち3着以内に来た頭数（消 が効いているかを見続けるため）。
    - ``top3``: 1〜3着の馬番と、その馬の前からの印（例 ``1着 11◎・2着 3△・3着 12▲``）。
    - ``plan``: 実際に買う買い目（買う計画の複勝・単勝・馬単・組の券種）の精算。
    - ``marks``: 全レースの印の買い目（AI だけの予想。「買う」のレースだけ数える）の精算。
    - ``logic``: AI＋ロジック予想（展開・クラスのロジックで見送ったレースは買わない）の精算。
    - ``high_payout``・``high_payout_of``: 高配当の買い目（``HighPayoutSummary``。1点 100円）の精算（全部の券種と、券種ごと）。
      予想に高配当の買い目が無ければ（前の版の予想・当日でない予想・買う点の無いレース）買わない。
    - ``public_all``・``public_shobu``: 的中実績の公開ルール（``PublicRule``）の全レースの段（直した ◎ の単勝 100円）と、勝負の段
      （直した ◎ の期待値が線以上のレースの、単勝と馬単 ◎→相手3頭を各 100円）の精算。
    - ``recommended``: 推奨買目（``RecommendedWide``。高配当のワイドのうち ◎ と印の馬の組を各 100円）の精算。
    - ``danger_won``・``logic_danger_won``: 消が1着になったか（AI だけの予想と、消のロジックで取り消した馬を除いた AI＋ロジック予想）。
    """

    def __init__(self, forecast: dict[str, Any], finishes: list[tuple[int, int]], payouts: DayPayouts,
                 styles: Mapping[int, str], decision: TypedDecision | None) -> None:
        self._forecast = forecast
        self._finishes = finishes
        self._payouts = payouts
        self._styles = styles
        self._rid = str(forecast["rid"])
        self._decision = decision

    @classmethod
    def rejudged(cls, forecast: dict[str, Any], finishes: list[tuple[int, int]], payouts: DayPayouts, styles: Mapping[int, str]) -> RaceResult:
        """保存した予想を今の決まりで判定し直した判断で精算する結果（試算）。"""
        return cls(forecast, finishes, payouts, styles, TypedDecision.of(forecast, TypedForecast.of(forecast, styles)))

    def rejudge(self) -> RaceResult:
        """同じ予想・着順・払戻のまま、今の決まりで判定し直した判断で精算する結果（試算）。"""
        return self.rejudged(self._forecast, self._finishes, self._payouts, self._styles)

    @property
    def decided(self) -> bool:
        """精算する判断（通知の記録か、判定し直した判断）があるか。"""
        return self._decision is not None

    @property
    def finished(self) -> bool:
        """着順と払戻が届いているか。"""
        return bool(self._finishes) and self._payouts.has(self._rid)

    def marks_line(self) -> str:
        """印の1行（例 ``◎11 ○13 ▲12``。◎○▲ だけ）。"""
        return " ".join(f"{mark}{self._horse(mark)}" for mark in ("◎", "○", "▲") if self._horse(mark) is not None)

    def top3(self) -> str:
        marks = {int(horse["horse_no"]): horse["mark"] for horse in self._forecast["horses"] if horse.get("horse_no") is not None}
        return "・".join(f"{finish}着 {number}{marks.get(number, '')}" for finish, number in self._finishes)

    def top_finish(self) -> str:
        """◎ の着順（1〜3着なら ``1着``、それ以外は ``着外``）。"""
        top = self._horse("◎")
        return next((f"{finish}着" for finish, number in self._finishes if number == top), "着外")

    def race_type(self) -> str:
        """レースの型の名前（的中狙い・高配当狙い・期待値狙い。判定できないレースと、判断の無いレースは空）。"""
        return (self._decision.kind or "") if self._decision is not None else ""

    def type_reason(self) -> str:
        """型を判定できなかった理由（判定できたレースと、判断の無いレースは空）。"""
        return self._decision.type_reason if self._decision is not None else ""

    def stakes_state(self) -> str:
        """重賞の買い目の区分（買い目あり・候補なし・消で除外・重賞の材料不足。重賞でないレースと、判断の無いレースは空）。"""
        return self._decision.stakes_state if self._decision is not None else ""

    def typed(self) -> Settled:
        """型ごとの買い目（通知に出した買い目）の精算。買わないレースと、判断の無いレースは投資 0。"""
        return self._settle(self._stakes())

    def typed_of(self, ticket_type: str) -> Settled:
        """型ごとの買い目のうち、1つの券種（券種の名前。例 ``ワイド``）の精算。その券種を買わないレースは投資 0。"""
        return self._settle([stake for stake in self._stakes() if stake[0] == ticket_type])

    def typed_upset(self) -> Settled:
        """型ごとの買い目のうち、大荒れの買い目（3連複が大荒れの見込みのレースの3連複）の精算。買わないレースは投資 0。"""
        return self._settle(self._stakes(UPSET_GROUP))

    def typed_huge(self) -> Settled:
        """型ごとの買い目のうち、超荒れの買い目（3連複が超荒れの見込みのレースの馬連 穴−強い人気馬 と3連複 穴−◎○▲−全頭）の精算。
        買わないレースは投資 0。"""
        return self._settle(self._stakes(HUGE_GROUP))

    def typed_stakes(self) -> Settled:
        """型ごとの買い目のうち、重賞の買い目（平地の重賞で、軸と相手の組から組の期待値で選ぶ3連複と3連単）の精算。買わないレースは投資 0。"""
        return self._settle(self._stakes(STAKES_GROUP))

    def typed_marks_line(self) -> str:
        """型ごとの印の1行（例 ``◎5 ○7 ▲3``）。印の無いレースは空。"""
        by_mark = {mark: number for number, mark in self._marked().items() if mark in ("◎", "○", "▲")}
        return " ".join(f"{mark}{by_mark[mark]}" for mark in ("◎", "○", "▲") if mark in by_mark)

    def typed_top_finish(self) -> str:
        """型ごとの ◎ の着順（1〜3着なら ``1着``、それ以外は ``着外``）。印の無いレースは空。"""
        top = self._decision.top if self._decision is not None else None
        if top is None:
            return ""
        return next((f"{finish}着" for finish, number in self._finishes if number == top), "着外")

    def typed_top3(self) -> str:
        """1〜3着の馬番と、型ごとの印（例 ``1着 11◎・2着 3注・3着 12－``。印の無い馬は ``－``）。印の無いレースは前からの印（``top3``）。"""
        marks = self._marked()
        if not marks:
            return self.top3()
        return "・".join(f"{finish}着 {number}{marks.get(number, _NO_MARK)}" for finish, number in self._finishes)

    def typed_marks_missed(self) -> bool:
        """型ごとの買い目を買って1点も当たらず、1〜3着が全部印の馬（消 を除く）だったか（印は当たったのに買い目で取れなかったレース）。"""
        settled = self.typed()
        placed = [number for _, number in self._finishes]
        marked = {number for number, mark in self._marked().items() if mark != _DANGER_MARK}
        return bool(settled.stake) and not settled.back and len(placed) >= _PLACES and all(number in marked for number in placed)

    def typed_danger_counts(self) -> tuple[int, int]:
        """型ごとの印の 消 の頭数と、そのうち3着以内に来た頭数。"""
        dangers = [number for number, mark in self._marked().items() if mark == _DANGER_MARK]
        placed = {number for _, number in self._finishes}
        return len(dangers), sum(1 for number in dangers if number in placed)

    def _stakes(self, group: str | None = None) -> list[tuple[str, str, int]]:
        """判断の買う点（``group`` を渡すとその区分だけ）。判断の無いレースは空。"""
        return self._decision.stakes(group) if self._decision is not None else []

    def _marked(self) -> dict[int, str]:
        """判断の、馬番 → 印（印の付いた馬だけ）。判断の無いレースは空。"""
        return self._decision.marked if self._decision is not None else {}

    def plan(self) -> Settled:
        plan = self._forecast.get("plan") or {}
        tickets = [(_PLACE, f"{int(pick['horse_no']):02d}", int(pick["yen"])) for pick in plan.get("picks") or ()]
        tickets += [(ticket["ticket_type"], ticket["combo"], int(ticket["yen"])) for ticket in plan.get("tickets") or ()]
        return self._settle(tickets)

    def marks(self) -> Settled:
        found = MarkReturn.of(self._forecast)
        if found is None or not found.buys:
            return Settled()
        return self._settle([(ticket["ticket_type"], ticket["combo"], yen) for rows in found.stakes.values() for ticket, _, yen in rows])

    def logic(self) -> Settled:
        return Settled() if self.logic_skip() else self.marks()

    def high_payout(self) -> Settled:
        return self._settle(HighPayoutSummary.of(self._forecast).stakes())

    def high_payout_of(self, ticket_type: str) -> Settled:
        """高配当の買い目のうち、1つの券種（券種の名前。例 ``ワイド``）の精算。"""
        return self._settle(HighPayoutSummary.of(self._forecast).stakes_of(ticket_type))

    def public_all(self) -> Settled:
        return self._settle(PublicRule.of(self._forecast).stakes_all())

    def public_shobu(self) -> Settled:
        return self._settle(PublicRule.of(self._forecast).stakes_shobu())

    def recommended(self) -> Settled:
        return self._settle(RecommendedWide.of(self._forecast).stakes())

    def logic_skip(self) -> str:
        """AI は買い、AI＋ロジック予想は見送ったレースなら、当たったロジックの名前（展開・クラス）。そうでなければ空。"""
        skip = LogicForecast().skip(self._forecast, self._styles)
        return skip.name if skip is not None else ""

    def danger_won(self) -> bool | None:
        """AI だけの予想の消が1着になったか。消が無いレースは None。"""
        return self._won(self._horse("消"))

    def logic_danger_won(self) -> bool | None:
        """AI＋ロジック予想の消（消のロジックで取り消した馬を除く）が1着になったか。消が無いレースは None。"""
        danger = self._horse("消")
        return None if danger == LogicForecast().cancelled_danger(self._forecast) else self._won(danger)

    def _won(self, number: int | None) -> bool | None:
        return None if number is None else (1, number) in self._finishes

    def _settle(self, tickets: list[tuple[str, str, int]]) -> Settled:
        stake = back = unknown = 0
        for ticket_type, combo, yen in tickets:
            stake += yen
            paid = self._payouts.yen(self._rid, ticket_type, combo)
            if paid is None:
                unknown += yen
            else:
                back += paid * yen // 100
        return Settled(stake, back, unknown)

    def _horse(self, mark: str) -> int | None:
        return next((int(horse["horse_no"]) for horse in self._forecast["horses"]
                     if horse.get("mark") == mark and horse.get("horse_no") is not None), None)
