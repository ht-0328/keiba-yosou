"""1レースの予想の結果を、人が読む文（型・印・買い目・◎ の近走）にする。発走前の通知と同じ判定（``TypedForecast``）を使う。"""

from __future__ import annotations

from typing import Any

from 今週の予想.bet_shapes import BetShapes
from 今週の予想.corrected_win import corrected_values
from 今週の予想.forecast_columns import HORSE_NAME, HORSE_NO, POPULARITY, REVERSE_EXACTA, WIN_ODDS
from 今週の予想.mark_return import MarkReturn
from 今週の予想.mark_rule import MARK_ORDER, NO_MARK, OUT_MARK, TOP_MARK
from 今週の予想.own_view import own_win_rank
from 今週の予想.shown_rule_name import ShownRuleName
from 今週の予想.ticket_rules import MARK_VALUE_LABELS
from 今週の予想.typed_forecast import TypedForecast

#: 型を判定できない予想（木曜・前日など）の、型と買い目の行。
LATER = "型と買い目: 当日の予想で、発走10分前のオッズで決める"


class RaceDescriber:
    """1レースの予想の結果（``RaceForecaster.forecast`` の辞書。保存した JSON と同じ形）を、発走前の通知と同じ判定（``TypedForecast``）で、
    型の行・印（馬ごとに人気・単勝オッズ・見立ての順位・期待値と、◎・☆・消 の理由）・注意・買い目・◎ の近走にした Markdown にする。
    次のレースの予想（スキル）と、開催日ごとのまとめ（``DaySummary``）が同じ文を使う。

    型を判定できない予想（木曜・前日）は、見立て（オッズを見ない予想）の印を出し、型と買い目は「当日の予想で決める」と書く。
    見立ても無い予想（見立てのモデルが入る前の版）は、前からの印を出す。
    印と関係なく組を選ぶ前からの買い方（実際に買う買い目・印の買い目・高配当の買い目・公開ルール・参考の買い目）は出さない
    （通知と食い違うため。予想の JSON には残るので、道具「その日の結果」で数えられる）。
    """

    def describe(self, forecast: dict[str, Any]) -> str:
        return "\n".join(self.lines(forecast))

    def lines(self, forecast: dict[str, Any]) -> list[str]:
        typed = TypedForecast.of(forecast)
        marks = typed.marks or _old_marks(forecast)
        lines = [f"### {forecast['title']}", f"時点: {forecast['timing']}（{forecast['timing_reason']}）。",
                 typed.type_line() if typed.race_type.judged else LATER,
                 *self._mark_lines(forecast, marks, typed.reasons if typed.marks else _old_reasons(forecast))]
        if typed.caution:
            lines.append(typed.caution)
        if typed.race_type.judged:
            lines.append(typed.bets.line())
        top = next((horse for horse in forecast["horses"] if _number_of(horse) is not None and marks.get(_number_of(horse)) == TOP_MARK), None)
        story = (top or {}).get("story") or {}
        if story.get("lines"):
            lines += ["◎ の近走（古い順）:", *story["lines"]]
        return lines

    @staticmethod
    def _mark_lines(forecast: dict[str, Any], marks: dict[int, str], reasons: dict[int, str]) -> list[str]:
        """印の付いた馬の行（◎○▲△☆注消 の順。同じ印は印を付けた順）。人気・単勝オッズ・見立ての順位・期待値を添え、◎・☆・消 には理由を添える。"""
        by_number = {_number_of(horse): horse for horse in forecast["horses"] if _number_of(horse) is not None}
        rank, values = own_win_rank(forecast), corrected_values(forecast)
        order = {mark: place for place, mark in enumerate(MARK_ORDER)}
        lines = []
        for number, mark in sorted(marks.items(), key=lambda item: order.get(item[1], len(order))):
            horse = by_number.get(number, {})
            popularity = horse.get(POPULARITY)
            line = f"{mark} {number:>2} {horse.get(HORSE_NAME, '')}"
            line += f"  {int(popularity)}番人気" if isinstance(popularity, (int, float)) else ""
            line += f" {horse[WIN_ODDS]}倍" if isinstance(horse.get(WIN_ODDS), (int, float)) else ""
            line += f"  見立て {rank[number]}位" if number in rank else ""
            line += f"  期待値 {values[number]:.2f}" if number in values else ""
            lines.append(f"{line}：{reasons[number]}" if reasons.get(number) else line)
        return lines

    def mark_returns(self, forecast: dict[str, Any], labels: tuple[str, ...] = MARK_VALUE_LABELS) -> tuple[str, list[str]] | None:
        """全レースの印の買い目（``MarkReturn``。買い方の名前が ``labels`` の点）の見出しの1行（買うか見送りか・合計・当たったときに戻る額）と、
        買い方ごとの行（同じ金額の組をまとめた形（``BetShapes``）と1点の金額。先頭の「- 」は付けない）。地方の推奨買目が使う。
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


def _number_of(horse: dict[str, Any]) -> int | None:
    """馬番（枠順がまだ無い木曜の予想では None）。"""
    return int(horse[HORSE_NO]) if horse.get(HORSE_NO) is not None else None


def _old_marks(forecast: dict[str, Any]) -> dict[int, str]:
    """前からの印（見立ての無い前の版の予想）。無印と、危険な人気馬でない消（前の版の予想）は出さない。"""
    return {_number_of(horse): horse["mark"] for horse in forecast["horses"]
            if _number_of(horse) is not None and horse["mark"] != NO_MARK and not (horse["mark"] == OUT_MARK and not horse.get("is_danger"))}


def _old_reasons(forecast: dict[str, Any]) -> dict[int, str]:
    """前からの印の理由（◎ と 消 だけ）。"""
    return {_number_of(horse): str(horse.get("mark_reason") or "") for horse in forecast["horses"]
            if _number_of(horse) is not None and horse["mark"] in (TOP_MARK, OUT_MARK)}
