"""その日の結果の、発走前の通知に出した買い目（型ごとの買い目）の表（レースごと・合計）を作る。"""

from __future__ import annotations

from datetime import date
from typing import Any

from 共通.render import Table

from 今週の予想.race_type import HIT, KINDS

from その日の結果.race_result import RaceResult, Settled

WAITING = "結果待ち"
#: 合計の表の、買い目を出す型を足した行の名前。
TYPE_TOTAL = "型の買い目（合計）"
#: 合計の表の、大荒れの買い目だけを抜き出した行の名前（大荒れの買い目を買ったレースがある日だけ出す）。
UPSET_TOTAL = "うち 大荒れの買い目"
#: 合計の表の、超荒れの買い目だけを抜き出した行の名前（超荒れの買い目を買ったレースがある日だけ出す）。
HUGE_TOTAL = "うち 超荒れの買い目"
#: 合計の表の、重賞の買い目だけを抜き出した行の名前（重賞の買い目を買ったレースがある日だけ出す）。
STAKES_TOTAL = "うち 重賞の買い目"
#: 型を判定できなかったレースの、型の欄の字。
_NO_TYPE = "-"
#: 通知の記録の無いレース（精算する判断の無いレース）の、型の欄の字。
NO_RECORD = "通知の記録なし"
#: 表の題に入れる、精算する買い目の呼び名。通知の記録を精算する表（ふつうの表）と、今の決まりで判定し直した試算の表。
NOTIFIED_LABEL = "通知の買い目"
ESTIMATE_LABEL = "今の決まりで判定し直した買い目（試算。通知した内容とは限らない）"
#: 型の行の下に内訳を出す券種の名前（その型で2つ以上の券種を買ったときだけ、買った券種の行を出す）。
_BREAKDOWN: tuple[str, ...] = ("単勝", "複勝", "馬単", "馬連", "ワイド", "3連複", "3連単")


class TypeTables:
    """``build`` は 1. レースごと（型・型ごとの印・1〜3着・◎ の着順・型ごとの買い目の 買った額 → 戻った額）と、
    2. 合計（型ごと（的中狙い・高配当狙い・期待値狙い）と、その合計の、買ったレース・当たったレース・投資・払戻・回収率・収支）を返す。
    通知に出した買い目だけを数える（公開ルールなどほかの買い方は、``DayTables`` の表で数える）。的中狙いのレースは印の買い目を出さないので、
    的中狙いの行は、重賞の買い目を買ったレースがある日だけ出す。
    型の買い目に2つ以上の券種があった型は、型の行の下に券種ごとの内訳の行（例 ``期待値狙いのうち 馬単``）を出す。
    大荒れの買い目（高配当狙いで、3連複が大荒れの見込みのレースの3連複）を買ったレースがある日は、合計の行の下に、それだけを抜き出した行を出す。
    超荒れの買い目（3連複が超荒れの見込みのレースの馬連 穴−強い人気馬 と3連複 穴−◎○▲−全頭）と、重賞の買い目（平地の重賞で、軸と相手の組から
    組の期待値で選ぶ3連複と3連単）も同じ。
    合計の表の注に、印は当たったのに買い目で取れなかったレースの数と、消 の馬が3着以内に来た頭数を出す（流れが働いているかを見続けるため）。
    結果の届いていないレースは「結果待ち」と出し、合計に入れない。
    精算するのは、結果（``RaceResult``）が持つ判断（発走前の通知が投稿のときに保存した通知の記録）。通知の記録の無いレースは、型の欄に
    「通知の記録なし」と出し、合計に入れない（合計の表の注に数を出す）。重賞の買い目を出すか決めたレースがあれば、その区分
    （買い目あり・候補なし・消で除外・重賞の材料不足）ごとの数も注に出す。
    ``label`` は表の題に入れる呼び名（今の決まりで判定し直した試算の表は ``ESTIMATE_LABEL``）。"""

    def __init__(self, label: str = NOTIFIED_LABEL) -> None:
        self._label = label

    def build(self, day: date, results: list[tuple[dict[str, Any], RaceResult]]) -> list[Table]:
        """``results`` は（予想の JSON, そのレースの結果）の並び（rid の順）。"""
        return [self._races(day, results), self._totals(day, results)]

    def _races(self, day: date, results: list[tuple[dict[str, Any], RaceResult]]) -> Table:
        rows = []
        for forecast, result in results:
            header = forecast.get("header") or {}
            kind = (result.race_type() or _NO_TYPE) if result.decided else NO_RECORD
            head = [f"{header.get('競馬場', '')} {header.get('R', '')}R", kind, result.typed_marks_line()]
            rows.append([*head, result.typed_top3(), result.typed_top_finish(), result.typed().text()] if result.finished else [*head, WAITING, "", ""])
        columns = ["レース", "型", "印", "1〜3着（馬番と印）", "◎", "型の買い目"]
        return Table(columns, rows, title=f"{day} の{self._label}（レースごと。買った額 → 戻った額）")

    def _totals(self, day: date, results: list[tuple[dict[str, Any], RaceResult]]) -> Table:
        arrived = [result for _, result in results if result.finished]
        finished = [result for result in arrived if result.decided]
        rows: list[list[Any]] = []
        for kind in KINDS:
            of_kind = [result for result in finished if result.race_type() == kind]
            if kind == HIT and not any(result.typed().stake for result in of_kind):
                continue
            rows.append(self._total(kind, [result.typed() for result in of_kind]))
            rows += self._breakdown(kind, of_kind)
        rows.append(self._total(TYPE_TOTAL, [result.typed() for result in finished]))
        for name, settled in ((UPSET_TOTAL, [result.typed_upset() for result in finished]), (HUGE_TOTAL, [result.typed_huge() for result in finished]),
                              (STAKES_TOTAL, [result.typed_stakes() for result in finished])):
            if any(one.stake for one in settled):
                rows.append(self._total(name, settled))
        counts = "・".join(f"{kind} {sum(1 for result in finished if result.race_type() == kind)}" for kind in KINDS)
        missed = sum(1 for result in finished if result.typed_marks_missed())
        dangers = [result.typed_danger_counts() for result in finished]
        note = (f"結果の届いたレース {len(arrived)}／予想のあるレース {len(results)}。{self._unrecorded(arrived)}型の内訳は {counts}。"
                f"{HIT}のレースは印の買い目を出さないので、{HIT}の行は、重賞の買い目を買ったレースがある日だけ出る。"
                "型の行の買ったレースは、買い目を出したレース。"
                f"買って外れたレースのうち、1〜3着が全部印の馬だったレースは {missed}。"
                f"消 の馬は {sum(count for count, _ in dangers)}頭で、うち3着以内に来たのは {sum(placed for _, placed in dangers)}頭。"
                "「…のうち 券種」の行は、その型の買い目を券種ごとに分けた内訳（2つ以上の券種を買った型だけ）。"
                f"「{UPSET_TOTAL}」の行は、3連複が大荒れの見込みのレースで買った大荒れの買い目（3連複）だけを抜き出したもの（型の行と合計の行にも入っている）。"
                f"「{HUGE_TOTAL}」の行は、3連複が超荒れの見込みのレースで買った超荒れの買い目（馬連・3連複）だけを抜き出したもの（同じく型の行と合計の行にも入っている）。"
                f"「{STAKES_TOTAL}」の行は、平地の重賞で買った重賞の買い目（重賞特化予想の1点を含む3連複・3連単）だけを抜き出したもの（同じく型の行と合計の行にも入っている）。"
                f"買い目の出なかったレースは数えない{self._stakes_states(finished)}")
        return Table(["買い目", "買ったレース", "当たったレース", "投資", "払戻", "回収率", "収支"], rows, title=f"{day} の{self._label}の合計", note=note)

    @staticmethod
    def _unrecorded(arrived: list[RaceResult]) -> str:
        """注に入れる、通知の記録の無いレースの数（無ければ空）。"""
        count = sum(1 for result in arrived if not result.decided)
        return f"うち通知の記録の無いレースは {count}（何を通知したか分からないので、合計に入れない）。" if count else ""

    @staticmethod
    def _stakes_states(finished: list[RaceResult]) -> str:
        """注に入れる、重賞の買い目の区分ごとのレースの数（重賞の買い目を出すか決めたレースが無ければ空）。"""
        states = [result.stakes_state() for result in finished if result.stakes_state()]
        counts = "・".join(f"{state} {states.count(state)}" for state in dict.fromkeys(states))
        return f"。重賞の買い目を出すか決めたレースの内訳は {counts}" if states else ""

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
