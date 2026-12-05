"""1レースの予想の結果を、人が読む文（印の付いた馬・買い目・◎ の理由と近走）にする。"""

from __future__ import annotations

from typing import Any

from yosou.review import names

from 今週の予想.bet_shapes import BetShapes
from 今週の予想.forecast_columns import REVERSE_EXACTA
from 今週の予想.high_payout_summary import LABEL as HIGH_PAYOUT_LABEL
from 今週の予想.high_payout_summary import HighPayoutSummary
from 今週の予想.mark_rule import NO_MARK, OUT_MARK, TOP_MARK
from 今週の予想.mark_return import MarkReturn
from 今週の予想.public_rule import PublicRule
from 今週の予想.race_grades import RaceGrades
from 今週の予想.race_plan import RacePlan
from 今週の予想.recommended_wide import RecommendedWide
from 今週の予想.shown_rule_name import ShownRuleName
from 今週の予想.ticket_pick import TicketPick
from 今週の予想.ticket_rules import (
    BET_RULES,
    HIGH_PAYOUT_LABELS,
    LONGSHOT_PLACE_LABEL,
    MARK_VALUE_LABELS,
    PLACE_LABEL,
    POINT_YEN,
    POOL_TRIO_RULES,
    STAKES_TRIFECTA_LABEL,
    UPSET_EXACTA_LABEL,
    UPSET_TRIO_LABELS,
)

#: 単勝・馬単用の財布で買う券種（単勝（期待値）と、◎の単勝の期待値が 1.00 以上のレースの ◎ の馬単）。
WIN_WALLET_TICKETS: tuple[str, ...] = ("単勝", "馬単")
#: 組の期待値の買い目を書く券種の順（実際に買うのは、今の決まりで採用したものだけが計画に入る）。
COMBO_LABELS: tuple[str, ...] = ("枠連", "馬連", "馬単", "ワイド", "3連複", "3連単")
#: 重賞で勝負する券種（重賞の3連単。組の期待値の高い順に10点）。
STAKES_TICKETS: tuple[str, ...] = ("3連単",)
#: 印で組む買い方（08 の 2 の印のルールの、軸から流す形を除いた6つ。単勝 ◎・ワイド・馬連・馬単 ◎→○▲☆・3連複・3連単）。重賞の通知に出す。
MARK_RULE_LABELS: tuple[str, ...] = tuple(rule.label for rule in BET_RULES[:6])
#: 全レースの印の買い目の見出し（見込みの回収率を添える）。
MARK_RETURN_LABEL = "印の買い目（全レース）"
#: 実際に買う買い目（期待値とオッズを1点ずつ添える行）で、組を書き出す点数の上限（期待値の高い順にここまで）。
REFERENCE_SHOWN = 10
#: 参考の買い目に出さない、比べるためだけの行（2モデル一致で絞った行）の目印。
REFERENCE_SKIP = "2モデル一致"
#: 参考の買い目に出さない、馬の集まりから組む3連複（荒れ具合で形を決める行は別に出し、ほかは道具「印の成績」で比べるための行）。
_POOL_TRIO_LABELS: frozenset[str] = frozenset(rule.label for rule in POOL_TRIO_RULES)
#: 参考の買い目に出さない、高配当の買い目（「高配当の買い目」の段に別に出す）。
_HIGH_PAYOUT_LABELS: frozenset[str] = frozenset(HIGH_PAYOUT_LABELS.values())


class RaceDescriber:
    """1レースの予想の結果（``RaceForecaster.forecast`` の辞書。保存した JSON と同じ形）を、印の付いた馬・危険な人気馬・
    買い目（実際に買うものと、高配当の買い目と、参考）・◎ の理由と近走だけに絞った Markdown にする。
    次のレースの予想（スキル）と、開催日ごとのまとめ（``DaySummary``）が同じ文を使う。

    ``plan`` はそのレースの買う計画（``RacePlan``）。あれば複勝の参加の種類と金額、単勝・馬単・組の期待値の買い目の金額を書く。
    無ければ（財布かオッズが無い）、複勝は期待値が線以上の馬だけを書く。
    """

    def describe(self, forecast: dict[str, Any], plan: RacePlan | None = None) -> str:
        return "\n".join(self.lines(forecast, plan))

    def lines(self, forecast: dict[str, Any], plan: RacePlan | None = None) -> list[str]:
        lines = [f"### {forecast['title']}",
                 f"時点: {forecast['timing']}（{forecast['timing_reason']}）。{RaceGrades.from_dict(forecast).text()}。"]
        for horse in forecast["horses"]:
            # 無印（－）の馬は出さない。前の版の予想（印の無い馬も「消」）は、危険な人気馬でない消を出さない
            if horse["mark"] == NO_MARK or (horse["mark"] == OUT_MARK and not horse.get("is_danger")):
                continue
            lines.append(self._horse_line(horse))
        lines += self._ticket_lines(forecast, plan)
        top = next((horse for horse in forecast["horses"] if horse["mark"] == TOP_MARK), None)
        if top is not None:
            lines.append(f"◎ の理由: {top['summary']}")
            # 近走の文（道具「近走の文」が付けた行。前の版の予想には無い）
            story = top.get("story") or {}
            if story.get("lines"):
                lines.append("◎ の近走（古い順）:")
                lines += story["lines"]
        return lines

    def _horse_line(self, horse: dict[str, Any]) -> str:
        popularity = int(horse["popularity"]) if isinstance(horse.get("popularity"), (int, float)) else "-"
        # 馬番は、枠順がまだ無い木曜（出走馬名表）の予想では無い
        horse_no = str(horse["horse_no"]) if horse.get("horse_no") is not None else "-"
        line = (f"{horse['mark']} {horse_no:>2} {horse['horse_name']}  {popularity}人気 {horse.get('win_odds') or '-'}倍"
                f"  3着内 {horse['probability'] * 100:.0f}%  単勝の期待値 {_number(horse.get('win_value'))}"
                f"  複勝の期待値 {_number(horse.get('place_value'))}")
        if horse.get("is_danger"):
            line += "  （危険な人気馬なので消）"
        return line

    def _place_lines(self, forecast: dict[str, Any], plan: RacePlan | None) -> list[str]:
        """複勝の行。計画があれば参加の種類・金額・理由、無ければ期待値が線以上の馬だけ。"""
        by_number = {horse["horse_no"]: horse for horse in forecast["horses"]}
        if plan is not None:
            if not plan.picks:
                return [f"- 複勝: なし（{plan.reason}）"]
            shown = "・".join(f"{pick.horse_no} {by_number.get(pick.horse_no, {}).get('horse_name', '')}"
                              f"（期待値 {_number(pick.value)}、{pick.yen:,}円）" for pick in plan.picks)
            return [f"- 複勝（{plan.kind}）: {shown}  合計 {plan.place_yen:,}円", f"  （{plan.reason}）"]
        place = []
        for ticket in forecast["tickets"]:
            if ticket["rule"] != PLACE_LABEL:
                continue
            horse = by_number.get(ticket["horses"][0], {})
            note = f"（期待値 {_number(horse.get('place_value'))}" + (f"、{ticket['dropped']}で外す）" if ticket["dropped"] else "）")
            place.append(f"{ticket['label']} {horse.get('horse_name', '')}{note}")
        return ["- 複勝: " + ("・".join(place) if place else "なし") + "（財布かオッズが無いので金額は出さない）"]

    def _ticket_lines(self, forecast: dict[str, Any], plan: RacePlan | None) -> list[str]:
        """買い目の行。先頭に推奨買目（``RecommendedWide``。高配当のワイドのうち ◎ と印の馬の組。1点 ``POINT_YEN`` 円）の1行、
        続けて実際に買う複勝・単勝・馬単・組の期待値・6番人気以下の複勝の買い目（今の決まり）と、荒れ具合で形を決める3連複と、
        全レースの印の買い目と、高配当の買い目（``HighPayoutSummary``。財布には入れず、1点 ``POINT_YEN`` 円で数えた点数と金額）と、
        的中実績の公開ルール（``PublicRule``。全レースと勝負の2段。財布には入れない）と、
        参考の券種（ワイド・馬連・3連複・3連単など）。"""
        lines = [RecommendedWide.of(forecast).line(), "実際に買う買い目:", *self._place_lines(forecast, plan)]
        win_picks, combo_picks, longshot_picks, stakes_picks = self._split(plan)
        lines += self._bought_lines(WIN_WALLET_TICKETS, win_picks, "")
        if not win_picks:
            lines.append("- 単勝・馬単: なし（単勝（期待値）の馬がいない。馬単は ◎の単勝の期待値が 1.00 以上のレースだけ。くわしくは下の理由）")
        lines += self._bought_lines(COMBO_LABELS, combo_picks, "（組の期待値）")
        if not combo_picks:
            lines.append("- 組の期待値の買い目（枠連・馬連・馬単・ワイド・3連複・3連単）: なし（"
                         + ("当日の予想でないので買わない" if forecast.get("timing") != "当日" else "組の期待値が線以上の組が無いか、下の理由のとおり") + "）")
        lines += self._bought_lines((PLACE_LABEL,), longshot_picks, "（6番人気以下）")
        if not longshot_picks:
            lines.append(self._longshot_none_line(forecast))
        if plan is not None and plan.graded:
            lines += self._bought_lines(STAKES_TICKETS, stakes_picks, "（重賞）")
            if not stakes_picks:
                lines.append("- 3連単（重賞）: なし（" + ("当日の予想で、組の期待値の高い順に10点を買う" if forecast.get("timing") != "当日" else "下の理由のとおり") + "）")
        if plan is not None and plan.ticket_reason:
            lines.append(f"  （{plan.ticket_reason}）")
        bought = {pick.ticket_type for pick in win_picks} | {f"{pick.ticket_type}（組の期待値）" for pick in combo_picks}
        bought |= {LONGSHOT_PLACE_LABEL} if longshot_picks else set()
        lines.append(self._upset_trio_line(forecast))
        returns = self.mark_returns(forecast)
        if returns is None:
            lines.append(f"{MARK_RETURN_LABEL}: なし（当日の予想で出す）")
        else:
            lines += [f"{MARK_RETURN_LABEL}: {returns[0]}", *(f"- {line}" for line in returns[1])]
        lines += self._high_payout_lines(forecast)
        lines += PublicRule.of(forecast).lines()
        lines.append(f"参考の買い目（回収率 100% 超えをまだ確かめられていない買い方。金額は1点 {POINT_YEN}円で数えた額）:")
        shown = ShownRuleName(forecast.get("horses"))
        if returns is None and shown.note():
            lines.append(f"（{shown.note()}）")
        # 買い方は予想に入っている順（MarkTickets が組んだ順。前の版の予想は買い方の名前が違うことがあるので、名前の一覧では引かない）
        for rule in dict.fromkeys(ticket["rule"] for ticket in forecast["tickets"]):
            if rule in (PLACE_LABEL, LONGSHOT_PLACE_LABEL, STAKES_TRIFECTA_LABEL, UPSET_EXACTA_LABEL) or rule in _POOL_TRIO_LABELS or rule in _HIGH_PAYOUT_LABELS \
                    or REFERENCE_SKIP in rule or rule in bought \
                    or (returns is not None and rule in MARK_VALUE_LABELS):
                continue
            lines.append(self._reference_line(rule, [ticket for ticket in forecast["tickets"] if ticket["rule"] == rule], shown.of(rule)))
        return lines

    def bought(self, forecast: dict[str, Any], plan: RacePlan | None) -> list[tuple[str, int]]:
        """実際に買う買い目の行（``lines`` の「実際に買う買い目」と同じ書き方。先頭の「- 」は付けない）と、その行の金額。
        買わない券種の行（「なし」）は出さない（発走前の通知の短い文と表の画像）。計画が無ければ、荒れ具合で形を決める3連複だけ。"""
        rows: list[tuple[str, int]] = []
        if plan is not None and plan.picks:
            rows.append((self._place_lines(forecast, plan)[0].removeprefix("- "), plan.place_yen))
        win_picks, combo_picks, longshot_picks, stakes_picks = self._split(plan)
        for labels, picks, suffix in ((WIN_WALLET_TICKETS, win_picks, ""), (COMBO_LABELS, combo_picks, "（組の期待値）"),
                                      ((PLACE_LABEL,), longshot_picks, "（6番人気以下）"), (STAKES_TICKETS, stakes_picks, "（重賞）")):
            for label in labels:
                chosen = [pick for pick in picks if pick.ticket_type == label]
                if chosen:
                    rows.append((self._bought_lines((label,), chosen, suffix)[0].removeprefix("- "), sum(pick.yen for pick in chosen)))
        trio = [ticket for ticket in forecast["tickets"] if ticket["rule"] in UPSET_TRIO_LABELS and not ticket["dropped"]]
        if trio:
            rows.append((self._upset_trio_line(forecast).removeprefix("- "), POINT_YEN * len(trio)))
        return rows

    @staticmethod
    def _split(plan: RacePlan | None) -> tuple[list[TicketPick], list[TicketPick], list[TicketPick], list[TicketPick]]:
        """計画の単勝・馬単（の財布）、組の期待値、6番人気以下の複勝、重賞の3連単。"""
        tickets = plan.tickets if plan is not None else ()
        win_picks = [pick for pick in tickets if pick.kind not in (names.MATCH_COMBO, names.MATCH_LONGSHOT, names.MATCH_STAKES)]
        combo_picks = [pick for pick in tickets if pick.kind == names.MATCH_COMBO]
        longshot_picks = [pick for pick in tickets if pick.kind == names.MATCH_LONGSHOT]
        stakes_picks = [pick for pick in tickets if pick.kind == names.MATCH_STAKES]
        return win_picks, combo_picks, longshot_picks, stakes_picks

    def _longshot_none_line(self, forecast: dict[str, Any]) -> str:
        """6番人気以下の複勝を買わないときの行。当日の予想でなければ、今の候補（当日の予想で買うかを決め直す）を書く。"""
        candidates = [ticket["label"] for ticket in forecast["tickets"] if ticket["rule"] == LONGSHOT_PLACE_LABEL and not ticket["dropped"]]
        if forecast.get("timing") != "当日":
            shown = f"今の候補は {'・'.join(candidates)}" if candidates else "今は候補がいない"
            return f"- 複勝（6番人気以下）: なし（当日の予想で買う。{shown}）"
        return "- 複勝（6番人気以下）: なし（複勝オッズより来ると見る6番人気以下の馬がいないか、下の理由のとおり）"

    def _upset_trio_line(self, forecast: dict[str, Any]) -> str:
        """3連複の荒れ具合で形を決める3連複（``UPSET_TRIO_RULES``。そのレースの荒れ具合の形が1つだけ予想に入っている。固いは買わない）の行。
        金額は1点 ``POINT_YEN`` で数えた額。"""
        tickets = [ticket for ticket in forecast["tickets"] if ticket["rule"] in UPSET_TRIO_LABELS]
        if not tickets:
            return "- 3連複（荒れ具合で形を決める）: なし（固いレースか、3連複の荒れ具合の予想が無いか、その形に合う馬がいない）"
        return self._reference_line(tickets[0]["rule"], tickets)

    def _bought_lines(self, labels: tuple[str, ...], picks: list[TicketPick], suffix: str) -> list[str]:
        """実際に買う券種ごとの行（組・期待値・オッズと、1点の額 × 点数）。"""
        lines = []
        for label in labels:
            chosen = sorted((pick for pick in picks if pick.ticket_type == label), key=lambda pick: -(pick.value or 0.0))
            if not chosen:
                continue
            shown = "・".join(f"{pick.label}（" + (f"期待値 {_number(pick.value)}・" if pick.value is not None and suffix else "")
                             + f"オッズ {_number(pick.odds, 1)}）" for pick in chosen[:REFERENCE_SHOWN])
            more = f" ほか {len(chosen) - REFERENCE_SHOWN}点" if len(chosen) > REFERENCE_SHOWN else ""
            total = sum(pick.yen for pick in chosen)
            lines.append(f"- {label}{suffix}: {shown}{more}  1点 {chosen[0].yen:,}円 × {len(chosen)}点 = {total:,}円")
        return lines

    def mark_returns(self, forecast: dict[str, Any], labels: tuple[str, ...] = MARK_VALUE_LABELS) -> tuple[str, list[str]] | None:
        """全レースの印の買い目（``MarkReturn``。買い方の名前が ``labels`` の点。既定は中央の印の買い目）の見出しの1行
        （買うか見送りか・合計・当たったときに戻る額）と、買い方ごとの行（同じ金額の組をまとめた形（``BetShapes``）と1点の金額。先頭の「- 」は付けない）。
        当日の予想でないか、買い目が無ければ None。"""
        found = MarkReturn.of(forecast, labels)
        if found is None:
            return None
        lines = []
        shown = ShownRuleName(forecast.get("horses"))
        for rule, rows in found.stakes.items():
            points = BetShapes().staked_text([(ticket["label"], yen) for ticket, _, yen in rows])
            lines.append(f"{shown.of(rule)}（{len(rows)}点 計 {sum(yen for _, _, yen in rows):,}円）: {points}")
        reverse = forecast.get(REVERSE_EXACTA)
        if reverse:
            judge = shown.of("馬単の裏（○▲☆→◎）も買う") if reverse["buys"] else "線に届かないので、裏は買わない"
            lines.append(shown.of(f"裏（◎ が2・3着で1着が ○▲☆）の確率 {reverse['probability']:.0%}（線 {reverse['line']:.0%}）: ") + judge)
        if shown.note():
            lines.append(shown.note())
        return found.heading(), lines

    def high_payout_bets(self, forecast: dict[str, Any]) -> list[str]:
        """高配当の買い目の投稿の行（発走前の通知の書き方。1行目は見出し（決まり・1点の額・合計）で、続けて券種ごとに「- 」で始まる行。
        全部の組を、まとめて買える形（``BetShapes``）で書く）。
        当日の予想で買う点が無ければ「高配当の買い目: なし（理由）」の1行（利用者が「出ていない」のか「無い」のかを見分けられるように）。
        当日でない予想と、高配当の買い目を持たない前の版の予想は空。"""
        summary = HighPayoutSummary.of(forecast)
        if summary.points:
            return [summary.heading(), *summary.notice_lines()]
        if not summary.race_day or not summary.conditions:
            return []
        return [f"{HIGH_PAYOUT_LABEL}: なし（{summary.none_reason()}）"]

    @staticmethod
    def _high_payout_lines(forecast: dict[str, Any]) -> list[str]:
        """高配当の買い目の段。見出し（決まり・点数・金額）と、券種ごとの行（組は全部書く。利用者がそのまま買うため）。買う点が無ければ「なし（理由）」の1行。"""
        summary = HighPayoutSummary.of(forecast)
        if not summary.points:
            return [f"{HIGH_PAYOUT_LABEL}: なし（{summary.none_reason()}）"]
        return [f"{summary.heading()}:", *(f"- {line}" for line in summary.detail_lines())]

    def mark_bets(self, forecast: dict[str, Any]) -> list[str]:
        """印で組む買い方（``MARK_RULE_LABELS``）の行（参考の買い目と同じ書き方で、先頭の「- 」は付けない。金額は1点 ``POINT_YEN`` で数えた額）。
        予想に無い買い方（印の付かない ☆ のワイドなど）は出さない。"""
        shown = ShownRuleName(forecast.get("horses"))
        return [self._reference_line(rule, [ticket for ticket in forecast["tickets"] if ticket["rule"] == rule], shown.of(rule)).removeprefix("- ")
                for rule in MARK_RULE_LABELS if any(ticket["rule"] == rule for ticket in forecast["tickets"])]

    def _reference_line(self, rule: str, tickets: list[dict[str, Any]], shown: str | None = None) -> str:
        """参考の買い方1つの行。点数・金額の目安と、買う組の全部を投票の画面でまとめて買える形（``BetShapes``。フォーメーション・流し・ボックス）
        で書く。トリガミで外す組は数だけ。``shown`` は見せる名前（``ShownRuleName``。無ければ ``rule`` のまま）。"""
        rule = shown or rule
        kept = [ticket for ticket in tickets if not ticket["dropped"]]
        yen = POINT_YEN * len(kept)
        dropped = f"（トリガミ・オッズ無しで外す {len(tickets) - len(kept)}点）" if len(kept) < len(tickets) else ""
        if not kept:
            return f"- {rule}: なし{dropped}"
        return f"- {rule}: {len(kept)}点 {yen:,}円  {BetShapes().text([ticket['label'] for ticket in kept])}{dropped}"


def _number(value: Any, digits: int = 2) -> str:
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) else "-"
