"""帯狙いの仮想運用の記録と精算から、成績の表を作る。"""

from __future__ import annotations

from collections import Counter
from typing import Any

from 共通.render import Table

from 帯狙い.virtual_rules import STRATEGIES

#: 通知の買い目（今までの予想）の行の名前。
NOTICE = "通知の買い目"
#: 一覧に出す、買ったレースの数の上限。
_LISTED = 60


class VirtualReport:
    """``tables`` は、記録（発走時刻の順に並べ直す）と精算（rid → 精算）から、次の表を返す。

    1. 買い方ごとの成績（対象・購入・帯・投資・払戻・回収率・最大の連敗・いちばん深い落ち込み・いちばん大きい払戻を除いた収支・帯の回数の見込み）。
       通知の買い目の行は、同じ対象のレースで、通知の記録がある分だけ。
    2. 記録の状況（対象外の理由ごとの数、発走の前に記録できた数、精算待ちの数）。
    3. 買ったレースの一覧（新しい順）。
    帯の回数の見込みは、買ったレースの「1レースの帯の確率」（その買い方が使った確率）の合計。精算の済んだレースだけを成績に数える。
    """

    def tables(self, records: list[dict[str, Any]], settlements: dict[str, dict[str, Any]]) -> list[Table]:
        ordered = sorted(records, key=lambda record: (record["発走時刻"], record["rid"]))
        targets = [record for record in ordered if not record["対象外の理由"]]
        settled = [record for record in targets if record["rid"] in settlements]
        rows = [self._row(strategy.name, self._bought(strategy.name, settled, settlements), len(settled)) for strategy in STRATEGIES]
        rows.append(self._row(NOTICE, self._noticed(settled, settlements), len(settled)))
        return [
            Table.from_records(rows, title="買い方ごとの成績（仮想。実際には買っていない）",
                               note=f"開催日 {len({record['開催日'] for record in settled})}日・精算の済んだ対象のレース {len(settled)}。"
                                    "買い目は、予想を作った時刻に見えていた発走前のオッズだけで決め、確定の払戻で精算した。"),
            self._status(ordered, targets, settled),
            self._listing(settled, settlements),
        ]

    @staticmethod
    def _bought(name: str, settled: list[dict[str, Any]], settlements: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        """その買い方が買ったレースの並び（発走時刻の順）。"""
        return [{**settlements[record["rid"]]["買い方"][name], "見込み": record["買い方"][name]["1レースの帯の確率"]}
                for record in settled if record["買い方"].get(name, {}).get("買う")]

    @staticmethod
    def _noticed(settled: list[dict[str, Any]], settlements: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        notices = [settlements[record["rid"]]["通知の買い目"] for record in settled]
        return [{**notice, "見込み": None} for notice in notices if notice is not None and notice["投資"] > 0]

    def _row(self, name: str, bought: list[dict[str, Any]], target_races: int) -> dict[str, Any]:
        cost, back = sum(item["投資"] for item in bought), sum(item["払戻"] for item in bought)
        top = max((item["払戻"] for item in bought), default=0)
        kinds = Counter(item["帯の種類"] for item in bought if item["帯"])
        expected = [item["見込み"] for item in bought if item["見込み"] is not None]
        return {
            "買い方": name, "対象のレース": target_races, "買ったレース": len(bought),
            "帯の回数": sum(kinds.values()), "うち100円の帯": kinds["100円の帯"], "うち複数口の帯": kinds["複数口の帯"],
            "帯の回数の見込み": round(sum(expected), 2) if expected else None,
            "的中したレース": sum(item["払戻"] > 0 for item in bought), "投資": cost, "払戻": back,
            "回収率": round(back / cost, 3) if cost else None,
            "最大の連敗": self._longest_miss(bought), "いちばん深い落ち込み": self._deepest_fall(bought),
            "いちばん大きい払戻": top, "いちばん大きい払戻を除いた収支": back - top - cost,
        }

    @staticmethod
    def _longest_miss(bought: list[dict[str, Any]]) -> int:
        longest = run = 0
        for item in bought:
            run = 0 if item["払戻"] > 0 else run + 1
            longest = max(longest, run)
        return longest

    @staticmethod
    def _deepest_fall(bought: list[dict[str, Any]]) -> int:
        """収支の山（0 以上）からいちばん深く落ちた額。"""
        profit = peak = fall = 0
        for item in bought:
            profit += item["払戻"] - item["投資"]
            peak = max(peak, profit)
            fall = max(fall, peak - profit)
        return fall

    @staticmethod
    def _status(ordered: list[dict[str, Any]], targets: list[dict[str, Any]], settled: list[dict[str, Any]]) -> Table:
        reasons = Counter(record["対象外の理由"] for record in ordered if record["対象外の理由"])
        rows = [["記録したレース", len(ordered)], ["対象のレース", len(targets)],
                ["うち発走の前に記録した", sum(not record["発走を過ぎて記録したか"] for record in targets)],
                ["うち発走を過ぎてから、保存してあった発走前の入力で記録した", sum(record["発走を過ぎて記録したか"] for record in targets)],
                ["精算待ち", len(targets) - len(settled)]]
        rows += [[f"対象外: {reason}", count] for reason, count in sorted(reasons.items())]
        return Table(["項目", "レース"], rows, title="記録の状況",
                     note="発走を過ぎてから記録した分も、使う入力は予想を作った時刻までに発表された値だけ（着順・払戻・確定オッズは読まない）。")

    @staticmethod
    def _listing(settled: list[dict[str, Any]], settlements: dict[str, dict[str, Any]]) -> Table:
        rows = []
        for record in reversed(settled):
            result = settlements[record["rid"]]["買い方"]
            rows += [[record["開催日"], record["rid"], name, len(bet["買い目"]), bet["金額"], result[name]["払戻"], result[name]["帯の種類"]]
                     for name, bet in record["買い方"].items() if bet["買う"]]
        return Table(["開催日", "rid", "買い方", "点数", "金額", "払戻", "帯"], rows[:_LISTED], title=f"買ったレース（新しい順。{_LISTED} 行まで）")
