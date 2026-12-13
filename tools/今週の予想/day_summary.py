"""1開催日の保存してある予想から、人が読むまとめ（一覧・買うレース・レースごとの型と印と買い目）の Markdown を作る。"""

from __future__ import annotations

from datetime import date
from itertools import groupby
from typing import Any

from 共通.render import Table, to_markdown

from 今週の予想.day_planner import GRADED_CLASSES
from 今週の予想.forecast_store import ForecastStore
from 今週の予想.mark_rule import OUT_MARK, TOP_MARK
from 今週の予想.plan_store import PlanStore
from 今週の予想.race_describer import RaceDescriber
from 今週の予想.typed_forecast import TypedForecast
from 今週の予想.win5_plan import Win5Plan
from 今週の予想.win5_record_store import Win5RecordStore
from 今週の予想.win5_section import Win5Section

#: 一覧の列。
OVERVIEW_COLUMNS: list[str] = ["場R", "レース名", "条件", "発走", "時点", "型", "◎", "○", "▲", "消", "買い目"]
#: 曜日の字（``date.weekday`` の順）。
WEEKDAYS = "月火水木金土日"
#: 見出しに書く時点の順。
TIMING_ORDER: tuple[str, ...] = ("当日", "前日", "木曜")
#: 型を判定できない予想（木曜・前日）の、型と買い目の欄。
LATER_CELL = "当日に決める"
#: 買うレースが無い日の文。
NOTHING_BOUGHT_TEXT = "（買い目の出たレースはありません。型と買い目は、当日の予想で発走10分前のオッズで決めます）"
#: 短い版で、レースの文が1つも無いときの文。
NOTHING_FEATURED_TEXT = "（平地の重賞と買い目の出たレースはありません。全レースの文は同じフォルダの まとめ.md にあります）"


class DaySummary:
    """1開催日のまとめの Markdown。保存してある予想（``<置き場所>/<開催日>/<rid>.json``）だけから作り、DB は開かない（forecast.py が予想している間でも出せる）。

    中身は、見出し（予想した数と時点の内訳・買い目の合計）→ 一覧（1行1レース。型・◎○▲・消・買い目）→ 買うレース（型の買い目の出たレース）→
    WIN5（その日の WIN5 の予想の記録があるときだけ。``Win5Section``）→ 競馬場ごとにレースの文（``RaceDescriber``）。
    型・印・買い目は、発走前の通知と同じ判定（``TypedForecast``）。型を判定できない予想（木曜・前日）は、見立ての印と「当日に決める」。
    ``brief=True`` は、レースの文を平地の重賞と買い目の出たレースだけにする（チャットに貼れる長さ）。
    """

    def __init__(self, forecasts: ForecastStore, plans: PlanStore | None = None, describer: RaceDescriber | None = None,
                 win5: Win5RecordStore | None = None) -> None:
        self._forecasts = forecasts
        self._plans = plans or PlanStore(forecasts)
        self._describer = describer or RaceDescriber()
        self._win5 = win5 or Win5RecordStore.beside(forecasts)

    def markdown(self, day: date, *, brief: bool = False) -> str:
        forecasts = self._forecasts.load_day(day)
        title = f"# {day.isoformat()}（{WEEKDAYS[day.weekday()]}） の予想のまとめ"
        if not forecasts:
            return f"{title}\n\n（予想がありません）\n"
        typed = {forecast["rid"]: TypedForecast.of(forecast) for forecast in forecasts}
        win5 = self._win5_lines(day, self._plans.load(day))
        lines = [title, "", *self._head(forecasts, typed), *win5[:1], "",
                 "## 一覧", "", to_markdown(self._overview(forecasts, typed)), "",
                 "## 買うレース", "", *self._bought_lines(forecasts, typed), "",
                 *win5[1:], *self._race_sections(forecasts, typed, brief)]
        return "\n".join(lines).rstrip("\n") + "\n"

    def _win5_lines(self, day: date, payload: dict[str, Any] | None) -> list[str]:
        """WIN5 の予想の記録がある日だけ、[見出しの1行, 節の行…]。無い日は空。"""
        record = self._win5.load(day)
        if record is None:
            return []
        plan = Win5Plan.from_dict(payload["win5"]) if payload and payload.get("win5") else None
        section = Win5Section()
        return [section.head_line(record, plan), *section.lines(record, plan)]

    @staticmethod
    def _head(forecasts: list[dict[str, Any]], typed: dict[str, TypedForecast]) -> list[str]:
        """見出しの箇条書き（予想した数と時点の内訳・買い目の合計・全頭の根拠の場所）。"""
        counts = {timing: sum(1 for forecast in forecasts if forecast["timing"] == timing) for timing in TIMING_ORDER}
        counts.update({forecast["timing"]: counts.get(forecast["timing"], 0) + 1 for forecast in forecasts if forecast["timing"] not in TIMING_ORDER})
        breakdown = "・".join(f"{timing} {count}" for timing, count in counts.items() if count)
        made_at = max((forecast.get("made_at") or "" for forecast in forecasts), default="")
        bought = [found for found in typed.values() if found.bets.tickets]
        total = sum(found.bets.yen for found in bought)
        return [f"- 予想 {len(forecasts)} レース（{breakdown}）。作った時刻 {made_at[:16].replace('T', ' ')}（いちばん新しいもの）",
                f"- 型の買い目（発走前の通知と同じ）: {len(bought)} レース・合計 {total:,}円" if bought
                else "- 型の買い目（発走前の通知と同じ）: まだ無い（当日の予想で、発走10分前のオッズで決める）",
                "- 全頭の予想根拠（馬ごとの確率・総合・良い点と悪い点・近走）は同じフォルダの <rid>.md。画面は検索画面の「今週の予想」タブ"]

    def _overview(self, forecasts: list[dict[str, Any]], typed: dict[str, TypedForecast]) -> Table:
        """一覧の表（1行1レース。rid の順 = 競馬場のコード・レース番号の順）。"""
        return Table(OVERVIEW_COLUMNS, [self._overview_row(forecast, typed[forecast["rid"]]) for forecast in forecasts])

    @staticmethod
    def _overview_row(forecast: dict[str, Any], found: TypedForecast) -> list[Any]:
        header = forecast.get("header") or {}
        by_number = {int(horse["horse_no"]): horse for horse in forecast["horses"] if horse.get("horse_no") is not None}
        marks = found.marks or {number: horse["mark"] for number, horse in by_number.items()}
        first = {mark: number for number, mark in reversed(list(marks.items()))}
        dangers = [number for number, mark in marks.items() if mark == OUT_MARK]
        name, klass = header.get("レース名") or "", header.get("クラス") or ""
        judged = found.race_type.judged
        return [f"{header.get('競馬場', '')} {header.get('R', '')}R",
                f"{name}（{klass}）" if name else klass,
                f"{header.get('コース', '')} {header.get('距離', '')}m {header.get('頭数', '')}頭",
                header.get("発走", ""),
                forecast["timing"],
                found.type_line().removeprefix("型: ").split("（", 1)[0] if judged else LATER_CELL,
                _horse_text(by_number.get(first.get(TOP_MARK))),
                _horse_text(by_number.get(first.get("○"))),
                _horse_text(by_number.get(first.get("▲"))),
                "・".join(_horse_text(by_number.get(number)) for number in dangers),
                (f"{found.bets.yen:,}円" if found.bets.tickets else "なし") if judged else LATER_CELL]

    @staticmethod
    def _bought_lines(forecasts: list[dict[str, Any]], typed: dict[str, TypedForecast]) -> list[str]:
        """型の買い目の出たレース（1レース1行）。"""
        lines = []
        for forecast in forecasts:
            found, header = typed[forecast["rid"]], forecast.get("header") or {}
            if found.bets.tickets:
                lines.append(f"- {header.get('競馬場', '')} {header.get('R', '')}R（{header.get('発走', '')}）{found.type_line().removeprefix('型: ')}: "
                             f"{found.bets.line()}")
        return lines or [NOTHING_BOUGHT_TEXT]

    def _race_sections(self, forecasts: list[dict[str, Any]], typed: dict[str, TypedForecast], brief: bool) -> list[str]:
        """競馬場ごとの見出しと、レースごとの文。短い版は平地の重賞と買い目の出たレースだけ。"""
        lines: list[str] = []
        for venue, group in groupby(forecasts, key=lambda forecast: (forecast.get("header") or {}).get("競馬場", "")):
            shown = [forecast for forecast in group if not brief or self._featured(forecast, typed[forecast["rid"]])]
            if not shown:
                continue
            lines += [f"## {venue}", ""]
            for forecast in shown:
                lines += [*self._describer.lines(forecast), ""]
        if brief and not lines:
            lines.append(NOTHING_FEATURED_TEXT)
        return lines

    @staticmethod
    def _featured(forecast: dict[str, Any], found: TypedForecast) -> bool:
        """短い版に文を載せるレースか（平地の重賞か、型の買い目の出たレース）。"""
        return bool(found.bets.tickets) or str((forecast.get("header") or {}).get("クラス", "")) in GRADED_CLASSES


def _horse_text(horse: dict[str, Any] | None) -> str:
    """馬番と馬名と人気（枠順がまだ無い木曜の予想は馬名だけ）。"""
    if horse is None:
        return ""
    text = horse["horse_name"] if horse.get("horse_no") is None else f"{horse['horse_no']} {horse['horse_name']}"
    return text + (f"（{int(horse['popularity'])}番人気）" if isinstance(horse.get("popularity"), (int, float)) else "")
