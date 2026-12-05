"""その日の結果の合計を、Discord に投稿する短い文にする（Discord は表を描けないので、買い方ごとに1行）。"""

from __future__ import annotations

from datetime import date
from typing import Any

from 共通.render import Table

from その日の結果.race_result import RaceResult

#: 合計の表（``DayTables`` の2つ目の表）の列の位置。
_NAME, _BOUGHT, _HIT, _STAKE, _BACK, _RATE, _BALANCE = range(7)


class DayDigest:
    """文は 見出し（結果の届いたレースの数）・型ごとの ◎ の着順の数・合計の表の1行ずつ（型ごと・3つの型の合計・公開ルールの単勝・通知の買い目の全部。
    買ったレース・当たったレース・投資 → 払戻・回収率・収支）・買ったレースの無い行をまとめた1行。
    通知に出した買い目（型ごとの買い目と公開ルールの単勝）の成績だけを書く（ほかの買い方の成績は、添付の表で見る）。
    結果の届いていないレースは数えない（見出しに「結果待ち」の数を出す）。"""

    def text(self, day: date, results: list[tuple[dict[str, Any], RaceResult]], totals: Table) -> str:
        """``results`` は（予想の JSON, そのレースの結果）の並び、``totals`` は ``TypeTables`` の合計の表。"""
        finished = [result for _, result in results if result.finished]
        bought = [row for row in totals.rows if row[_BOUGHT]]
        skipped = [str(row[_NAME]) for row in totals.rows if not row[_BOUGHT]]
        lines = [self._heading(day, len(finished), len(results)), self._top(finished), *(self._line(row) for row in bought)]
        if skipped:
            lines.append(f"買ったレースなし: {'・'.join(skipped)}")
        return "\n".join(lines)

    @staticmethod
    def _heading(day: date, finished: int, total: int) -> str:
        waiting = f"・結果待ち {total - finished}" if total > finished else ""
        return f"**{day} 中央の成績**（結果の届いたレース {finished}／予想のあるレース {total}{waiting}）"

    @staticmethod
    def _top(finished: list[RaceResult]) -> str:
        """型ごとの印の ◎ の着順の数（型を判定できなかったレースは数えない）。"""
        top = [result.typed_top_finish() for result in finished]
        return f"◎: 1着 {top.count('1着')}・2着 {top.count('2着')}・3着 {top.count('3着')}・着外 {top.count('着外')}"

    @staticmethod
    def _line(row: list[Any]) -> str:
        return (f"{row[_NAME]}: {row[_BOUGHT]}レース中 {row[_HIT]}レース的中　{row[_STAKE]} → {row[_BACK]}"
                f"（回収率 {row[_RATE]}・収支 {row[_BALANCE]}）")
