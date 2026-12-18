"""その日の結果の表を作って、ファイルに書く。"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

from 共通 import render

from その日の結果.day_report import OUT_DIR
from その日の結果.day_sheet import DaySheet
from その日の結果.day_tables import DayTables
from その日の結果.race_result import RaceResult
from その日の結果.type_tables import ESTIMATE_LABEL, TypeTables

#: 今の決まりで判定し直した試算を書くフォルダの名前（その日の結果の置き場所の下）。
ESTIMATE_FOLDER = "試算"


class DaySheets:
    """通知の記録を精算した表と、今の決まりで判定し直した試算を、別のファイルに分けて書く（混ぜない）。

    - ``write`` は、通知の記録が1つでもある日は、通知した判断を精算した表を ``<置き場所>/<開催日>.md`` に書く。
      通知の記録が1つも無い日（通知の記録を取り始める前の日など）は、そのファイルに触らず、試算（``estimate``）を書く。
    - ``estimate`` は、保存した予想を今の決まりで判定し直した試算を ``<置き場所>/試算/<開催日>.md`` に書く
      （当時の通知の内容とは限らない。決まりを変えると数字が変わる）。

    どちらも、通知の買い目の表（``TypeTables``）のあとに、ほかの買い方の表（``DayTables``。予想の JSON だけで決まる）を続ける。"""

    def __init__(self, out_dir: Path = OUT_DIR) -> None:
        self._out = Path(out_dir)

    def write(self, day: date, results: list[tuple[dict[str, Any], RaceResult]]) -> DaySheet:
        if any(result.decided for _, result in results):
            return self._write(day, results, TypeTables(), self._out / f"{day}.md", estimate=False)
        return self.estimate(day, results)

    def estimate(self, day: date, results: list[tuple[dict[str, Any], RaceResult]]) -> DaySheet:
        rejudged = [(forecast, result.rejudge()) for forecast, result in results]
        return self._write(day, rejudged, TypeTables(ESTIMATE_LABEL), self._out / ESTIMATE_FOLDER / f"{day}.md", estimate=True)

    @staticmethod
    def _write(day: date, results: list[tuple[dict[str, Any], RaceResult]], typed: TypeTables, path: Path, estimate: bool) -> DaySheet:
        type_tables = typed.build(day, results)
        tables = [*type_tables, *DayTables().build(day, results)]
        path.parent.mkdir(parents=True, exist_ok=True)
        render.write(render.render(tables, "markdown"), path, fmt="markdown")
        return DaySheet(path, tuple(tables), type_tables[1], tuple(results), estimate)
