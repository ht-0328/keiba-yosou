"""1開催日の予想から、買うレース（勝負・ノルマ参加（日）・買わない）と買い目の金額を決める（設計書「買うレースと買い目を決める」03・08 の 1・2）。"""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from typing import Any

import duckdb

from yosou.review import names
from yosou.shared.feature import PredictionTiming
from yosou.shared.repository.place_pool_repository import PlacePoolRepository
from yosou.shared.win_value import HIGH

from 今週の予想 import forecast_columns as columns
from 今週の予想.danger_first import DangerFirst
from 今週の予想.mark_rule import OUT_MARK
from 今週の予想.race_plan import NO_BET, PlacePick, RacePlan
from 今週の予想.stakes_combo_pick import StakesComboPick
from 今週の予想.ticket_pick import TicketPick
from 今週の予想.ticket_rules import (
    ALL_COMBO_VALUE_RULES,
    COMBO_VALUE_LABELS,
    HIGH_RACE_LABELS,
    LONGSHOT_PLACE_LABEL,
    PLACE_LABEL,
    is_graded,
    STAKES_POINTS,
    STAKES_VALUE_LINE,
    WIN_VALUE_LABEL,
)
from 今週の予想.typed_forecast import TypedForecast
from 今週の予想.wallet import COMBO_WALLET, LONGSHOT_WALLET, WIN_WALLET, Wallet

#: 勝負レースの1日の上限（重賞は別枠。利用者の決定）。
RACES_PER_DAY = 3
#: 勝負レースから外す頭数（7頭以下は複勝が2着までになる）。
MIN_FIELD_SIZE = 8
#: 期待値がこれ以上の複勝は 2単位（ただしケリー基準の4分の1と、レースの予算を超えない）。
DOUBLE_VALUE_LINE = 1.40
#: ノルマ参加（日）の点数。重賞はノルマ参加にしない（重賞の買い目で勝負する。利用者の決定 2026-11-14）。
POLICY_DAY_POINTS = 1
#: 複勝1点の上限: その複勝プールの売上の見込み（100円 = 1票）の 0.5%。
POOL_SHARE_LIMIT = 0.005
#: 単勝・馬単用の財布で買う買い方の名前 → 1点の額を決める券種（単勝（期待値）と、◎の期待値 1.00 以上のレースの馬単）。
_WIN_WALLET_RULES: dict[str, str] = {WIN_VALUE_LABEL: "単勝", **{label: label for label in HIGH_RACE_LABELS}}
NEWCOMER_CLASS = "新馬"


class DayPlanner:
    """1開催日の予想の結果（``RaceForecaster.forecast`` の辞書）から、次の順で買うレースを決める。

    1. 平地の重賞は常に勝負レース（1日3つの枠の外）。見込みの利益 E（複勝の買い目の Σ（期待値 − 1））が 0 より大きければ
       複勝も買う。買い目が無い場合や予算で購入を止める場合も、参加の種類は勝負のまま。
    2. 重賞以外で、新馬戦・7頭以下を除いた E > 0 のレースを、E の大きい順に1日 3つまで勝負レースにする。
    3. 勝負も重賞も無い日は、最大の期待値 M がいちばん高いレースをノルマ参加（日）の予備にする。
    4. 複勝とは別に、当日の予想では、単勝（期待値）（1番人気が 2.3倍以上のレースで、単勝の期待値 1.0 以上・5倍以下の馬を1点）を買い、
       ◎ の単勝の期待値が 1.00 以上のレースは馬単（◎→○▲☆）も買う（勝負（単勝・馬単）。08 の 2）。1点の額は単勝・馬単用の財布から
       （``Wallet.point_yen``）。前日の予想では買わない（確かめたのは当日の予想だけ）。トリガミとオッズの無い組は買わない。
    5. さらに別に、当日の予想では、組の期待値で選ぶ枠連・馬連・馬単・ワイド・3連複・3連単（買い目の ``<券種>（組の期待値）``。決まりは
       ``ALL_COMBO_VALUE_RULES``）を買う
       （勝負（組の期待値）。08 の 2）。1点の額は組の期待値用の財布から（``Wallet.point_yen``）。前日の予想では買わない。
    6. さらに別に、当日の予想では、6番人気以下で3着以内の確率が複勝オッズから見た3着以内率より 0.05 以上高い馬の複勝
       （買い目の ``LONGSHOT_PLACE_LABEL``）を全部買う（勝負（穴馬の複勝）。08 の 2）。1点の額は穴馬の複勝用の財布から。前日の予想では買わない。
    7. さらに別に、当日の予想では、平地の重賞なら、重賞の買い目（``StakesComboPick``。軸（重賞特化予想の1位）とその相手（2〜7位）だけの組のうち、
       組の期待値 1.0 以上・1,000倍以下で、消 の馬を含まない3連複（組の確率 0.5% 以上）を期待値の高い順に5点と、3連単（組の確率 0.2% 以上）を同じく10点。両方無ければ重賞特化予想の3連複を最大1点）。
       勝負レースの予算を3連複と3連単に半分ずつ配り、1点はそれを点数で割った額（3連複は予算 ÷ 10、3連単は予算 ÷ 20）。前日の予想では買わない。
    金額は財布（``Wallet``）の予算から。勝負は1点 = 予算 ÷ 3（期待値 1.40 以上は 2単位、ただしケリー基準の4分の1とレースの予算の中）、
    ノルマ参加（日）は1点。複勝1点はその複勝プールの売上の見込みの 0.5% まで。
    勝負の複勝の合計が勝負用の残高の 20% を超えれば、E の小さいレースから複勝を外す。勝負用の財布が初めの 70% を下回っていればその財布からは買わない。
    """

    def __init__(self, wallet: Wallet) -> None:
        self._wallet = wallet

    def plan(self, con: duckdb.DuckDBPyConnection, day: date, forecasts: list[dict[str, Any]]) -> list[RacePlan]:
        # オッズがまだ無い重賞は、勝負の区分だけ先に決める。買い目や金額は決めない。
        pending = [RacePlan(f["rid"], f["title"], f["timing"], names.MATCH, "平地の重賞なので勝負（オッズ待ち）", 0.0, None, True)
                   for f in forecasts if not f.get("odds_known") and is_graded(f.get("header"))]
        plans = [self._classify(forecast) for forecast in forecasts if forecast.get("odds_known")]
        if not plans:
            return pending
        plans = self._cap_matches(plans)
        if not pending and not any(plan.kind == names.MATCH for plan in plans):
            plans = self._with_reserve(plans)
        stopped = self._wallet.stopped(day)
        priced = [self._priced(con, day, plan, stopped) for plan in plans]
        return self._with_tickets(self._within_day_cap(priced, day), forecasts, day) + pending

    def _classify(self, forecast: dict[str, Any]) -> RacePlan:
        header = forecast.get("header", {})
        graded = is_graded(header)
        picks = self._place_candidates(forecast)
        profit = sum(max(pick.value - 1.0, 0.0) for pick in picks if pick.value is not None and pick.odds is not None)
        max_value = max((horse.get(columns.PLACE_VALUE) or 0.0 for horse in forecast["horses"]), default=None)
        base = RacePlan(forecast["rid"], forecast["title"], forecast["timing"], NO_BET, "", profit, max_value, graded, tuple(picks))
        if graded:
            detail = f"複勝の見込みの利益 E = {profit:.2f}単位" if profit > 0 else "複勝の買い方に合う馬はいない"
            return replace(base, kind=names.MATCH, reason=f"平地の重賞なので勝負（{detail}）")
        if str(header.get("クラス", "")) == NEWCOMER_CLASS:
            return replace(base, reason="新馬戦は勝負レースにしない（過去の走が無く、補正が効かない）")
        if (header.get("頭数") or 0) < MIN_FIELD_SIZE:
            return replace(base, reason="7頭以下は複勝が2着までになるので勝負レースにしない")
        if profit > 0:
            return replace(base, kind=names.MATCH, reason=f"見込みの利益 E = {profit:.2f}単位 > 0")
        return replace(base, reason="複勝の買い方（◎の期待値 1.00 以上・16頭以上のレースで、期待値 1.1 以上・複勝 5倍以下）に合う馬がいない")

    def _place_candidates(self, forecast: dict[str, Any]) -> list[PlacePick]:
        """複勝の候補: 消を除く全頭を複勝の期待値の高い順に（勝負レースは複勝の買い目に選ばれた馬だけ、ノルマ参加は選ばれなくても上から買う）。
        オッズは、複勝の買い目（``MarkTickets`` の複勝の買い方で選ばれた馬）にあればその最低オッズで、選ばれた馬の目印にもなる（ほかの馬は None）。"""
        odds = {int(ticket["horses"][0]): ticket.get("odds") for ticket in forecast.get("tickets", [])
                if ticket.get("rule") == PLACE_LABEL and not ticket.get("dropped")}
        dropped = {int(ticket["horses"][0]) for ticket in forecast.get("tickets", []) if ticket.get("rule") == PLACE_LABEL and ticket.get("dropped")}
        picks = []
        for horse in forecast["horses"]:
            horse_no, value = horse.get(columns.HORSE_NO), horse.get(columns.PLACE_VALUE)
            if horse_no is None or value is None or horse.get(columns.MARK) == OUT_MARK or int(horse_no) in dropped:
                continue
            picks.append(PlacePick(int(horse_no), horse.get(columns.PROBABILITY), float(value), odds.get(int(horse_no)), 0))
        return sorted(picks, key=lambda pick: -(pick.value or 0.0))

    def _cap_matches(self, plans: list[RacePlan]) -> list[RacePlan]:
        """重賞以外の勝負レースを E の大きい順に3つまで残す。"""
        others = sorted([plan for plan in plans if plan.kind == names.MATCH and not plan.graded], key=lambda plan: -plan.profit_units)
        dropped = {plan.rid for plan in others[RACES_PER_DAY:]}
        return [replace(plan, kind=NO_BET, reason=f"見込みの利益 E = {plan.profit_units:.2f}単位 だが、その日の上位{RACES_PER_DAY}つに入らない")
                if plan.rid in dropped else plan for plan in plans]

    def _with_reserve(self, plans: list[RacePlan]) -> list[RacePlan]:
        """勝負も重賞も無い日の予備（最大の期待値 M がいちばん高いレース）をノルマ参加（日）にする。"""
        eligible = [plan for plan in plans if plan.kind == NO_BET and not plan.graded and plan.picks is not None and plan.max_value is not None
                    and "新馬" not in plan.reason and "7頭以下" not in plan.reason]
        if not eligible:
            return plans
        reserve = max(eligible, key=lambda plan: plan.max_value or 0.0)
        return [replace(plan, kind=names.POLICY_DAY, reason=f"勝負も重賞も無い日の予備（最大の期待値 M = {plan.max_value:.2f} がいちばん高い）")
                if plan.rid == reserve.rid else plan for plan in plans]

    def _priced(self, con: duckdb.DuckDBPyConnection, day: date, plan: RacePlan, stopped: bool) -> RacePlan:
        """参加の種類に合わせて、買う複勝と金額を決める。"""
        if plan.kind == NO_BET:
            return replace(plan, picks=())
        if plan.kind == names.MATCH and stopped:
            return plan.without_place("勝負用の財布が初めの 70% を下回ったので、勝負用の複勝は買わない")
        budget = self._wallet.budget(plan.kind, day)
        if plan.kind == names.MATCH and not plan.profit_units:
            return replace(plan, picks=(), budget_yen=budget)
        pool_cap = self._pool_cap(con, plan.rid)
        if plan.kind == names.MATCH:
            picks = self._match_picks(plan, budget, self._wallet.unit(day), pool_cap, day)
        else:
            picks = self._policy_picks(plan, budget, POLICY_DAY_POINTS, pool_cap)
        return replace(plan, picks=tuple(picks), budget_yen=budget)

    def _match_picks(self, plan: RacePlan, budget: int, unit: int, pool_cap: int | None, day: date) -> list[PlacePick]:
        """勝負レース: 複勝の買い目に選ばれた馬を期待値の高い順に最大3点、1点 1単位（1.40 以上は 2単位。ケリー基準の4分の1とレースの予算の中）。"""
        picks, spent = [], 0
        balance = self._wallet.balance("勝負用", self._wallet.month_start(day))
        for pick in [pick for pick in plan.picks if pick.value is not None and pick.odds is not None][:3]:
            yen = unit * (2 if pick.value >= DOUBLE_VALUE_LINE else 1)
            kelly = self._quarter_kelly(balance, pick)
            if kelly is not None:
                yen = min(yen, max(unit, kelly))
            yen = min(yen, budget - spent, pool_cap or yen)
            yen = int(yen // 100) * 100
            if yen < 100:
                break
            picks.append(replace(pick, yen=yen))
            spent += yen
        return picks

    def _policy_picks(self, plan: RacePlan, budget: int, points: int, pool_cap: int | None) -> list[PlacePick]:
        """ノルマ参加（日）: 期待値の高い順に最大 ``points`` 点（線に届かなくても少なくとも1点）。予算を等分（100円未満は切り捨て）。"""
        chosen = list(plan.picks[:points])
        if not chosen:
            return []
        each = max(100, int(budget / len(chosen) // 100) * 100)
        if pool_cap is not None:
            each = max(100, min(each, pool_cap))
        return [replace(pick, yen=each) for pick in chosen]

    def _quarter_kelly(self, balance: int, pick: PlacePick) -> int | None:
        """ケリー基準の4分の1 = 残高 × （p × b − 1）÷（b − 1）÷ 4（p は3着以内の確率、b は見込みの払戻倍率）。出せなければ None。"""
        if pick.probability is None or pick.value is None or not pick.probability:
            return None
        payout = pick.value / pick.probability   # 期待値 = 確率 × 見込みの払戻倍率
        if payout <= 1.0:
            return 0
        return int(balance * (pick.probability * payout - 1.0) / (payout - 1.0) / 4)

    def _pool_cap(self, con: duckdb.DuckDBPyConnection, rid: str) -> int | None:
        votes = PlacePoolRepository(con).read(rid)
        return None if votes is None else int(votes * 100 * POOL_SHARE_LIMIT // 100) * 100

    def _within_day_cap(self, plans: list[RacePlan], day: date) -> list[RacePlan]:
        """勝負の複勝の合計が1日の上限を超えれば、E の小さいものから複勝を外す。"""
        cap = self._wallet.day_cap(day)
        matches = sorted([plan for plan in plans if plan.kind == names.MATCH], key=lambda plan: -plan.profit_units)
        total, kept = 0, set()
        for plan in matches:
            if total + plan.place_yen <= cap:
                total += plan.place_yen
                kept.add(plan.rid)
        return [plan.without_place(f"1日の上限（勝負用の残高の 20% = {cap:,}円）を超えるので複勝を外した")
                if plan.kind == names.MATCH and plan.rid not in kept else plan for plan in plans]

    def _with_tickets(self, plans: list[RacePlan], forecasts: list[dict[str, Any]], day: date) -> list[RacePlan]:
        """当日の予想の単勝（期待値）と、◎の期待値 1.00 以上のレースの馬単を足し（4.）、当日の予想の組の期待値の買い目（5.）と
        6番人気以下の複勝（6.）と、重賞の買い目（7.）を足す。"""
        by_rid = {forecast["rid"]: forecast for forecast in forecasts}
        stopped = self._wallet.stopped(day, WIN_WALLET)
        yen = {label: self._wallet.point_yen(ticket_type, day) for label, ticket_type in _WIN_WALLET_RULES.items()}
        combo_stopped = self._wallet.stopped(day, COMBO_WALLET)
        combo_yen = {rule.label: self._wallet.point_yen(rule.ticket_type.label, day, COMBO_WALLET) for rule in ALL_COMBO_VALUE_RULES if rule.adopted}
        longshot_stopped = self._wallet.stopped(day, LONGSHOT_WALLET)
        longshot_yen = self._wallet.point_yen(PLACE_LABEL, day, LONGSHOT_WALLET)
        ticketed = [self._ticketed(plan, by_rid[plan.rid], yen, stopped) for plan in plans]
        combos = [self._combo_ticketed(plan, by_rid[plan.rid], combo_yen, combo_stopped) for plan in ticketed]
        longshots = [self._longshot_ticketed(plan, by_rid[plan.rid], longshot_yen, longshot_stopped) for plan in combos]
        stakes_stopped = self._wallet.stopped(day)
        return [self._stakes_ticketed(plan, by_rid[plan.rid], day, stakes_stopped) for plan in longshots]

    def _ticketed(self, plan: RacePlan, forecast: dict[str, Any], yen: dict[str, int], stopped: bool) -> RacePlan:
        """単勝（期待値）（どのレースでも）と、◎の期待値 1.00 以上のレースの馬単（◎→○▲☆）を、単勝・馬単用の財布の1点の額で足す。"""
        high = forecast.get(columns.WIN_VALUE_BAND) == HIGH
        wanted = [ticket for ticket in forecast.get("tickets", []) if not ticket.get("dropped")
                  and (ticket.get("rule") == WIN_VALUE_LABEL or (high and ticket.get("rule") in HIGH_RACE_LABELS))]
        if not wanted:
            return plan
        if forecast.get("timing") != PredictionTiming.RACE_DAY.label:
            return replace(plan, ticket_reason="単勝・馬単の買い目があるが前日の予想なので買わない（当日の予想で買う）")
        if stopped:
            return replace(plan, ticket_reason="単勝・馬単用の財布が初めの 70% を下回ったので、単勝・馬単を止めて線と買い方を見直す")
        tickets = tuple(TicketPick(ticket["ticket_type"], str(ticket["combo"]), str(ticket["label"]), ticket.get("value"), ticket.get("odds"),
                                   yen[ticket["rule"]]) for ticket in wanted if yen[ticket["rule"]] > 0)
        skipped = sorted({ticket["ticket_type"] for ticket in wanted if yen[ticket["rule"]] == 0})
        note = f"（{'・'.join(skipped)}は1点が 100円に届かないので買わない）" if skipped else ""
        parts = (["単勝（期待値）の馬がいる"] if any(ticket["rule"] == WIN_VALUE_LABEL for ticket in wanted) else []) +                 (["◎の単勝の期待値が 1.00 以上なので ◎ の馬単を買う"] if any(ticket["rule"] in HIGH_RACE_LABELS for ticket in wanted) else [])
        return replace(plan, tickets=tickets, ticket_reason=f"当日の予想で、{'・'.join(parts)}{note}")

    def _combo_ticketed(self, plan: RacePlan, forecast: dict[str, Any], yen: dict[str, int], stopped: bool) -> RacePlan:
        """当日の予想なら、組の期待値の買い目（トリガミとオッズの無い組を除く）を、組の期待値用の財布の券種ごとの1点の額で足す。"""
        chosen = [ticket for ticket in forecast.get("tickets", []) if ticket.get("rule") in COMBO_VALUE_LABELS and not ticket.get("dropped")]
        if forecast.get("timing") != PredictionTiming.RACE_DAY.label or not chosen:
            return plan
        if stopped:
            return replace(plan, ticket_reason=_joined(plan.ticket_reason, "組の期待値用の財布が初めの 70% を下回ったので、組の期待値の買い目を止めて見直す"))
        picks = tuple(TicketPick(ticket["ticket_type"], str(ticket["combo"]), str(ticket["label"]), ticket.get("value"), ticket.get("odds"),
                                 yen[ticket["rule"]], names.MATCH_COMBO)
                      for ticket in chosen if yen[ticket["rule"]] > 0)
        skipped = [label for label in COMBO_VALUE_LABELS if yen[label] == 0 and any(ticket["rule"] == label for ticket in chosen)]
        note = f"（{'・'.join(skipped)}は1点が 100円に届かないので買わない）" if skipped else ""
        kinds = "・".join(dict.fromkeys(ticket["ticket_type"] for ticket in chosen))
        reason = f"当日の予想で、組の期待値が線以上の組（{kinds}）が {len(chosen)}点あるので買う{note}"
        return replace(plan, tickets=plan.tickets + picks, ticket_reason=_joined(plan.ticket_reason, reason))


    def _longshot_ticketed(self, plan: RacePlan, forecast: dict[str, Any], yen: int, stopped: bool) -> RacePlan:
        """当日の予想なら、6番人気以下の複勝の買い目（トリガミとオッズの無い馬を除く）を、穴馬の複勝用の財布の1点の額で足す。"""
        chosen = [ticket for ticket in forecast.get("tickets", []) if ticket.get("rule") == LONGSHOT_PLACE_LABEL and not ticket.get("dropped")]
        if forecast.get("timing") != PredictionTiming.RACE_DAY.label or not chosen:
            return plan
        if stopped:
            return replace(plan, ticket_reason=_joined(plan.ticket_reason, "穴馬の複勝用の財布が初めの 70% を下回ったので、6番人気以下の複勝を止めて見直す"))
        if yen == 0:
            return replace(plan, ticket_reason=_joined(plan.ticket_reason, "6番人気以下の複勝は1点が 100円に届かないので買わない"))
        picks = tuple(TicketPick(ticket["ticket_type"], str(ticket["combo"]), str(ticket["label"]), ticket.get("value"), ticket.get("odds"),
                                 yen, names.MATCH_LONGSHOT) for ticket in chosen)
        reason = f"当日の予想で、6番人気以下で複勝オッズより来ると見る馬が {len(chosen)}頭いるので複勝を買う"
        return replace(plan, tickets=plan.tickets + picks, ticket_reason=_joined(plan.ticket_reason, reason))



    def _stakes_ticketed(self, plan: RacePlan, forecast: dict[str, Any], day: date, stopped: bool) -> RacePlan:
        """平地の重賞の当日の予想なら、重賞の買い目（``StakesComboPick``。軸とその相手だけの組のうち、組の期待値が線以上の3連複と3連単を、
        消 の馬を含む組を除いて、期待値の高い順に点数まで。無ければ重賞特化予想で3連複を最大1点。ただし、通知で今までの予想の買い目が出る重賞は、
        重賞特化予想の1点を買わない）を足す。1点の額は通常と重賞特化予想で共通。"""
        if not plan.graded:
            return plan
        if forecast.get("timing") != PredictionTiming.RACE_DAY.label:
            return replace(plan, ticket_reason=_joined(plan.ticket_reason, "重賞の買い目は当日の予想で買う（当日のオッズで組を選ぶ）"))
        # 今までの予想の買い目が出る重賞は、通知と同じく、重賞特化予想の1点を買わない。
        chosen = StakesComboPick.of(forecast, DangerFirst.of(forecast).dangers, special=not TypedForecast.of(forecast).bets.usual_bought)
        if not chosen.tickets:
            return replace(plan, ticket_reason=_joined(plan.ticket_reason, chosen.reason))
        if stopped:
            return replace(plan, ticket_reason=_joined(plan.ticket_reason, "勝負用の財布が初めの 70% を下回ったので、重賞の買い目を止めて見直す"))
        budget = self._wallet.budget(names.MATCH, day) / len(STAKES_POINTS)
        yen = {label: max(100, int(budget / points // 100) * 100) for label, points in STAKES_POINTS.items()}
        picks = tuple(TicketPick(ticket["ticket_type"], str(ticket["combo"]), str(ticket["label"]), ticket.get("value"), ticket.get("odds"),
                                 yen[ticket["rule"]], names.MATCH_STAKES) for ticket in chosen.tickets)
        bought = "・".join(f"{label} {count}点（{yen[label]:,}円ずつ）" for label in STAKES_POINTS
                          if (count := sum(1 for ticket in chosen.tickets if ticket["rule"] == label)))
        scope = f"軸 {chosen.axis} とその相手の組のうち、" if chosen.axis is not None else ""
        reason = f"平地の重賞なので、{scope}組の期待値 {STAKES_VALUE_LINE:.2f} 以上の組を期待値の高い順に買う（{bought}。勝負レースの予算を券種に同じ額ずつ）"
        if chosen.special:
            reason = f"通常の重賞の条件に届く組がないため、重賞特化予想で選ぶ（{bought}。組の期待値 {picks[0].value:.3f}、通常の条件未満）"
        return replace(plan, tickets=plan.tickets + picks, ticket_reason=_joined(plan.ticket_reason, reason))


def _joined(first: str, second: str) -> str:
    """理由の文をつなぐ（片方が空ならもう片方だけ）。"""
    return "。".join(part for part in (first, second) if part)
