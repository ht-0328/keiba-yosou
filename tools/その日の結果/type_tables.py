"""その日の結果の、発走前の通知に出した買い目（型ごとの買い目）の表（レースごと・合計）を作る。"""

from __future__ import annotations

from datetime import date
from typing import Any

from 共通.render import Table

from 今週の予想.race_type import AIMS, KINDS

from その日の結果.race_result import RaceResult, Settled

WAITING = "結果待ち"
#: 合計の表の、3つの型を足した行の名前。
TYPE_TOTAL = "型の買い目（合計）"
#: 合計の表の、大荒れの買い目だけを抜き出した行の名前（大荒れの買い目を買ったレースがある日だけ出す）。
UPSET_TOTAL = "うち 大荒れの買い目"
#: 合計の表の、超荒れの買い目だけを抜き出した行の名前（超荒れの買い目を買ったレースがある日だけ出す）。
HUGE_TOTAL = "うち 超荒れの買い目"
#: 型を判定できなかったレースの、型の欄の字。
_NO_TYPE = "-"
#: 型の行の下に内訳を出す券種の名前（その型で2つ以上の券種を買ったときだけ、買った券種の行を出す）。
_BREAKDOWN: tuple[str, ...] = ("単勝", "馬単", "馬連", "ワイド", "3連複")


class TypeTables:
    """``build`` は 1. レースごと（型・型ごとの印・1〜3着・◎ の着順・型ごとの買い目の 買った額 → 戻った額）と、
    2. 合計（型ごと・3つの型の合計の、買ったレース・当たったレース・投資・払戻・回収率・収支）を返す。
    通知に出した買い目だけを数える（公開ルールなどほかの買い方は、``DayTables`` の表で数える）。
    型の買い目に2つ以上の券種があった型（混戦・荒れるに高配当のワイド・3連複を足した日など）は、型の行の下に券種ごとの内訳の行（例 ``荒れるのうち ワイド``）を出す。
    大荒れの買い目（3連複が大荒れの見込みのレースの馬連か3連複。どの型のレースでも買う）を買ったレースがある日は、合計の行の下に、それだけを抜き出した行を出す。
    超荒れの買い目（3連複が超荒れの見込みのレースの馬連 穴−強い人気馬 と3連複 穴−◎○▲−全頭）も同じ。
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
        return Table(columns, rows, title=f"{day} の通知の買い目（レースごと。買った額 → 戻った額）")

    def _totals(self, day: date, results: list[tuple[dict[str, Any], RaceResult]]) -> Table:
        finished = [result for _, result in results if result.finished]
        rows: list[list[Any]] = []
        for kind in KINDS:
            of_kind = [result for result in finished if result.race_type() == kind]
            rows.append(self._total(f"{kind}（{AIMS[kind]}）", [result.typed() for result in of_kind]))
            rows += self._breakdown(kind, of_kind)
        rows.append(self._total(TYPE_TOTAL, [result.typed() for result in finished]))
        for name, settled in ((UPSET_TOTAL, [result.typed_upset() for result in finished]), (HUGE_TOTAL, [result.typed_huge() for result in finished])):
            if any(one.stake for one in settled):
                rows.append(self._total(name, settled))
        counts = "・".join(f"{kind} {sum(1 for result in finished if result.race_type() == kind)}" for kind in KINDS)
        note = (f"結果の届いたレース {len(finished)}／予想のあるレース {len(results)}。型の内訳は {counts}。"
                "型の行の買ったレースは、型の買う線を超えて買い目を出したレース。"
                "「…のうち 券種」の行は、その型の買い目を券種ごとに分けた内訳（2つ以上の券種を買った型だけ）。"
                f"「{UPSET_TOTAL}」の行は、3連複が大荒れの見込みのレースで買った馬連・3連複だけを抜き出したもの（型の行と合計の行にも入っている）。"
                f"「{HUGE_TOTAL}」の行は、3連複が超荒れの見込みのレースで買った馬連・3連複だけを抜き出したもの（同じく型の行と合計の行にも入っている）。"
                "買い目の出なかったレースは見送りで、数えない")
        return Table(["買い目", "買ったレース", "当たったレース", "投資", "払戻", "回収率", "収支"], rows, title=f"{day} の通知の買い目の合計", note=note)

    def _breakdown(self, kind: str, results: list[RaceResult]) -> list[list[Any]]:
        """1つの型の買い目の、券種ごとの内訳の行。買った券種が1つだけ（型の行と同じ）なら出さない。"""
        by_type = {ticket_type: [result.typed_of(ticket_type) for result in results] for ticket_type in _BREAKDOWN}
        bought = {ticket_type: settled for ticket_type, settled in by_type.items() if any(one.stake for one in settled)}
        if len(bought) < 2:
            return []
        return [self._total(f"{kind}のうち {ticket_type}", settled) for ticket_type, settled in bought.items()]

    @staticmethod
    def _total(name: str, settled: list[Settled]) -> list[Any]:
        bought = [one for one in settled if one.stake]
        stake, back = sum(one.stake for one in bought), sum(one.back for one in bought)
        rate = f"{back / stake:.1%}" if stake else "-"
        return [name, len(bought), sum(1 for one in bought if one.back > 0), f"{stake:,}円", f"{back:,}円", rate, f"{back - stake:+,}円"]
