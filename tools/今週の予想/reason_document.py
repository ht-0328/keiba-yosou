"""1レースの予想の結果を、全頭の予想根拠の Markdown にする。"""

from __future__ import annotations

import re
from typing import Any

from 今週の予想.corrected_win import corrected_win
from 今週の予想.race_grades import RaceGrades
from 今週の予想.typed_forecast import TypedForecast

#: 複勝の券種の名前（買い目の行から複勝だけを拾う）。
_PLACE = "複勝"
#: 印の付かなかった馬の字。
_NO_MARK = "－"
#: 総合の文の終わりの「→ 印（役割）: 理由。」の始まり（``HorseEvaluator`` の書き方）。
_MARK_ARROW = "→ "
#: 総合の文の中の、1着の確率と単勝の期待値の書き方（``HorseEvaluator`` と同じ形）。
_WIN_SENTENCE = re.compile(r"1着になる確率は [\d.]+%、単勝の期待値は [\d.]+。")


class ReasonDocument:
    """``RaceForecaster.forecast`` の辞書を、人が読む全頭の予想根拠の Markdown にする。

    頭にレースの時点と、そのレースの判断。そのあと全頭を3着以内の確率の高い順に、馬ごとに
    確率と期待値、総合の文（確率・市場との差・押し上げた／割り引いた分類・印とその理由）、良い点・悪い点（分類ごとの確率の動きと根拠の特徴量）、
    近走の文（近5走・敗因の候補・評価のことば）を並べる。前の版の結果（``story`` が無い）は近走を省く。

    発走前の通知に添付するので、通知と同じことを言う。レースの型を判定できる予想（当日の予想。``TypedForecast``）は、頭に 型の行（型と、買わないレースは見送り）・
    印・買い目を通知と同じ形で出し、馬ごとの印・1着の確率・単勝の期待値も通知と同じもの（型ごとの印、直した1着の確率 × 単勝オッズ）にする。
    型を判定できない予想（木曜・前日など）は、前からの形（期待度・前からの印・複勝の買い目）のまま出す。
    当日の平地の重賞は、重賞特化予想の順位の表を足す（印を重賞特化予想で出すレースも、今までの印のまま出すレースも）。
    """

    def markdown(self, forecast: dict[str, Any]) -> str:
        typed = TypedForecast.of(forecast)
        judged = typed.race_type.judged
        head = self._typed_head(forecast, typed) if typed.decided else self._head(forecast)
        if typed.graded and not typed.decided:
            head.insert(0, f"- {typed.type_line()}")
        lines = [f"# {forecast['title']} の全頭の予想根拠", "", *head, ""]
        if typed.stakes_note or typed.stakes_led:
            lines += self._stakes_ranking(forecast)
        fixed = corrected_win(forecast) if judged else {}
        for horse in forecast["horses"]:
            lines += self._horse(self._as_notified(horse, typed, fixed) if judged else horse)
        return "\n".join(lines)

    @staticmethod
    def _stakes_ranking(forecast: dict[str, Any]) -> list[str]:
        names = {horse["horse_no"]: horse["horse_name"] for horse in forecast["horses"]}
        if signs := forecast.get("stakes_signs"):
            return _sign_ranking(forecast, signs, names)
        lines = ["## 重賞特化予想", "",
                 "3着以内の予想に、同じ重賞へ同じ前走から来た馬が過去に市場の予想をどれだけ上回ったかを加味した順位です。"
                 "補正は順位だけに使い、組の期待値には加えません。", "",
                 "| 順位 | 馬番 | 馬名 | 同じ前走の延べ頭数 | 補正（ポイント） |", "|---:|---:|---|---:|---:|"]
        for rank, row in enumerate(forecast["stakes_forecast"], 1):
            number = row["horse_no"]
            change = f"{100 * row['adjustment']:+.2f}" if row["starts"] else "補正なし"
            lines.append(f"| {rank} | {number} | {names[number]} | {row['starts']} | {change} |")
        return [*lines, ""]

    def _head(self, forecast: dict[str, Any]) -> list[str]:
        marks = " ".join(f"{horse['mark']}{horse['horse_no']}" for horse in forecast["horses"] if horse["mark"] != _NO_MARK)
        place = [ticket["label"] + (f"（{ticket['dropped']}で外す）" if ticket.get("dropped") else "")
                 for ticket in forecast.get("tickets", []) if ticket["ticket_type"] == _PLACE]
        return [
            f"- 時点: {forecast['timing']}（{forecast['timing_reason']}）",
            f"- 予想: {forecast['model']}",
            *RaceGrades.from_dict(forecast).lines(),
            f"- 印: {marks or 'なし'}",
            f"- 複勝の買い目: {'・'.join(place) if place else 'なし'}",
            f"- 作成: {forecast['made_at']}",
        ]

    @staticmethod
    def _typed_head(forecast: dict[str, Any], typed: TypedForecast) -> list[str]:
        """通知と同じ判断（型の行・印・買い目・買い目に添える知らせ）。通知に出さない期待度・前からの印・複勝の買い目は書かない。"""
        marks = " ".join(f"{mark}{number}" for number, mark in typed.marks.items())
        bets = [f"- {typed.bets.line()}"] if len(typed.bets.parts) < 2 else [f"- 買い目（合計 {typed.bets.yen:,}円）:",
                                                                             *(f"  - {part}" for part in typed.bets.parts)]
        notes = [f"- {typed.bet_note()}"] if typed.bet_note() else []
        return [
            f"- 時点: {forecast['timing']}（{forecast['timing_reason']}）",
            f"- 予想: {forecast['model']}",
            f"- {typed.type_line()}",
            f"- 印: {marks or 'なし'}",
            *bets,
            *notes,
            f"- 作成: {forecast['made_at']}",
        ]

    @staticmethod
    def _as_notified(horse: dict[str, Any], typed: TypedForecast, fixed: dict[int, float]) -> dict[str, Any]:
        """馬の印・1着の確率・単勝の期待値・総合の文の印の部分を、通知と同じものに差し替えた写し。"""
        number = int(horse["horse_no"]) if horse.get("horse_no") is not None else None
        mark = typed.marks.get(number, _NO_MARK)
        reason = typed.reasons.get(number, "")
        body, arrow, _ = str(horse.get("summary") or "").rpartition(_MARK_ARROW)
        summary = (body if arrow else str(horse.get("summary") or "")) + f"{_MARK_ARROW}{mark}" + (f": {reason}。" if reason else "。")
        made = {**horse, "mark": mark}
        odds = horse.get("win_odds")
        if number in fixed and isinstance(odds, (int, float)):
            made["win_probability"], made["win_value"] = fixed[number], fixed[number] * float(odds)
            summary = _WIN_SENTENCE.sub(f"1着になる確率は {made['win_probability']:.1%}、単勝の期待値は {made['win_value']:.2f}。", summary)
        return {**made, "summary": summary}

    def _horse(self, horse: dict[str, Any]) -> list[str]:
        popularity = f"{horse['popularity']:.0f}番人気" if horse.get("popularity") is not None else "人気なし"
        odds = f" {horse['win_odds']}倍" if horse.get("win_odds") is not None else ""
        lines = [f"## {horse['rank']}. {horse['mark']} {horse['horse_no'] or ''} {horse['horse_name']}（{popularity}{odds}）", ""]
        lines.append(f"- 確率: {self._numbers(horse)}")
        lines.append(f"- 総合: {horse['summary']}")
        lines.append(f"- 良い点: {self._points(horse['good'])}")
        lines.append(f"- 悪い点: {self._points(horse['bad'])}")
        story = horse.get("story")
        if story is not None:
            lines.append("- 近走（古い順）:")
            lines += [f"  {line}" for line in story["lines"]]
        return lines + [""]

    def _numbers(self, horse: dict[str, Any]) -> str:
        parts = [f"3着以内 {horse['probability']:.1%}"]
        if horse.get("market_top3") is not None:
            parts.append(f"市場の見立て {horse['market_top3']:.1%}")
        if horse.get("win_probability") is not None:
            parts.append(f"1着 {horse['win_probability']:.1%}")
        if horse.get("win_value") is not None:
            parts.append(f"単勝の期待値 {horse['win_value']:.2f}")
        if horse.get("place_value") is not None:
            parts.append(f"複勝の期待値 {horse['place_value']:.2f}")
        return "・".join(parts)

    def _points(self, points: list[dict[str, Any]]) -> str:
        if not points:
            return "目立つものはない"
        texts = []
        for point in points:
            details = "／".join(f"{detail['name']} {detail['value']}" for detail in point["details"])
            texts.append(f"「{point['category']}」{point['effect']:+.1f}ポイント（{details}）")
        return "、".join(texts)


def _sign_ranking(forecast: dict[str, Any], signs: dict[str, Any], names: dict[int, str]) -> list[str]:
    """重賞の型で作った順位（``StakesSignForecast``）の表と、消 にした馬。"""
    lines = [f"## 重賞特化予想（{signs['name']} の型）", "",
             f"単勝の市場の確率に、{signs['name']} の過去 {signs['editions']} 開催から学んだ型の補正（勝ち馬の型・危険の合図・穴の型・来ない型）を足した順位です。"
             "◎ は補正した1着の確率、相手は補正した3着以内の確率で決めます。補正は印と、買い目の馬の絞り込みだけに使い、組の期待値には加えません。", "",
             "| 順位 | 印 | 馬番 | 馬名 | 1着（市場 → 補正） | 3着以内 | 当てはまった型 |", "|---:|---|---:|---|---|---:|---|"]
    for rank, row in enumerate(forecast["stakes_forecast"], 1):
        number = row["horse_no"]
        lines.append(f"| {rank} | {row['mark'] or _NO_MARK} | {number} | {names[number]} | {row['base_win']:.1%} → {row['win']:.1%} | "
                     f"{row['score']:.1%} | {row['signs']} |")
    for row in signs["dropped"]:
        lines.append(f"- 消 {row['horse_no']} {names[row['horse_no']]}: {row['reason']}")
    return [*lines, ""]
