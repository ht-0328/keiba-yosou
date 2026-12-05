"""その日の結果の、レースの型ごとの表（レースごと・合計）を作る。発走前の通知に出した買い目（型ごとの買い目）の成績。"""

from __future__ import annotations

from datetime import date
from typing import Any

from 共通.render import Table

from 今週の予想.race_type import AIMS, KINDS

from その日の結果.race_result import RaceResult, Settled

WAITING = "結果待ち"
#: 合計の表の、3つの型を足した行の名前。
TYPE_TOTAL = "型の買い目（合計）"
#: 型を判定できなかったレースの、型の欄の字。
_NO_TYPE = "-"


class TypeTables:
    """``build`` は 1. レースごと（型・型ごとの印・1〜3着・◎ の着順・型ごとの買い目の 買った額 → 戻った額）と、
    2. 合計（型ごとと3つの合計の、買ったレース・当たったレース・投資・払戻・回収率・収支）を返す。
    結果の届いていないレースは「結果待ち」と出し、合計に入れない。"""

    def build(self, day: date, results: list[tuple[dict[str, Any], RaceResult]]) -> list[Table]:
        """``results`` は（予想の JSON, そのレースの結果）の並び（rid の順）。"""
        return [self._races(day, results), self._totals(day, results)]

    @staticmethod
    def _races(day: date, results: list[tuple[dict[str, Any], RaceResult]]) -> Table:
        rows = []
        for forecast, result in results:
            header = forecast.get("header") or {}
            head = [f"{header.get('競馬場', '')} {header.get('R', '')}R", result.race_type() or _NO_TYPE, result.typed_marks_line()]
            rows.append([*head, result.top3(), result.typed_top_finish(), result.typed().text()] if result.finished else [*head, WAITING, "", ""])
        columns = ["レース", "型", "印", "1〜3着（馬番と前からの印）", "◎", "型の買い目"]
        return Table(columns, rows, title=f"{day} の型ごとの買い目（レースごと。買った額 → 戻った額）")

    def _totals(self, day: date, results: list[tuple[dict[str, Any], RaceResult]]) -> Table:
        finished = [result for _, result in results if result.finished]
        rows = [self._total(f"{kind}（{AIMS[kind]}）", [result.typed() for result in finished if result.race_type() == kind]) for kind in KINDS]
        rows.append(self._total(TYPE_TOTAL, [result.typed() for result in finished]))
        counts = "・".join(f"{kind} {sum(1 for result in finished if result.race_type() == kind)}" for kind in KINDS)
        note = (f"結果の届いたレース {len(finished)}／予想のあるレース {len(results)}。型の内訳は {counts}。"
                "買ったレースは、型の買う線を超えて買い目を出したレース")
        return Table(["型", "買ったレース", "当たったレース", "投資", "払戻", "回収率", "収支"], rows, title=f"{day} の型ごとの合計", note=note)

    @staticmethod
    def _total(name: str, settled: list[Settled]) -> list[Any]:
        bought = [one for one in settled if one.stake]
        stake, back = sum(one.stake for one in bought), sum(one.back for one in bought)
        rate = f"{back / stake:.1%}" if stake else "-"
        return [name, len(bought), sum(1 for one in bought if one.back > 0), f"{stake:,}円", f"{back:,}円", rate, f"{back - stake:+,}円"]
