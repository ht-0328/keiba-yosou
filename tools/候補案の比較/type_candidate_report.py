"""候補案「型に全頭の確率を使う」を、今の決まりと同じレースで比べる表を作る。"""

from __future__ import annotations

from collections import Counter
from typing import Any

from 共通.render import Table

from 今週の予想.full_field_type_candidate import NAME
from 今週の予想.typed_decision import TypedDecision

from 候補案の比較.candidate_race import CandidateRace
from 候補案の比較.paired_interval import PairedInterval

#: 型を決めるのに見る人気上位の頭数（``RaceType`` の ``HIT_HEADS`` と同じ）。
_HEADS = 2


class TypeCandidateReport:
    """``build`` は表を2つ返す。

    1. 消 のいたレースの、残りの馬（消 でなく、出走した馬）の3着以内の確率の誤差（Brier）。今の決まりは 消 の確率を配り直した値、
       候補は全頭で出したままの値。馬ごとの平均と、レースごとの平均の平均の2通り。差（候補 − 今）が負なら、候補のほうが誤差が小さい。
    2. 型が変わるレースの、数・変わり方・1・2番人気が実際に3着以内に来た頭数・今の決まりと候補の買い目の成績（見送りで失う的中を見る）。
    型の線は比べている間は動かさない。区間は開催日ごとにまとめて選び直した95%区間（``PairedInterval``）。
    """

    def build(self, races: list[CandidateRace]) -> list[Table]:
        found = [(race, race.candidate(NAME)) for race in races]
        found = [(race, made) for race, made in found if made is not None]
        return [self._errors(found), self._changes(found)]

    def _errors(self, found: list[tuple[CandidateRace, dict[str, Any]]]) -> Table:
        horse_rows, race_rows = [], []
        for race, made in found:
            pairs = self._pairs(race, made)
            if not made["消"] or not pairs:
                continue
            now = [(spread - placed) ** 2 for spread, _, placed in pairs]
            raw = [(full - placed) ** 2 for _, full, placed in pairs]
            horse_rows += [(race.day, 1.0, one, 1.0, other) for one, other in zip(now, raw)]
            race_rows.append((race.day, 1.0, sum(now) / len(now), 1.0, sum(raw) / len(raw)))
        rows = [self._error_row("馬ごとの平均", horse_rows), self._error_row("レースごとの平均の平均", race_rows)]
        note = (f"消 のいたレース {len(race_rows)}・残りの馬 {len(horse_rows)}頭。誤差は（確率 − 3着以内に来たら 1）の2乗の平均で、小さいほどよい。"
                "差は 候補 − 今。区間の上の端が 0 より小さければ、候補のほうが誤差が小さいと言える")
        return Table(["数え方", "今（配り直した確率）", "候補（全頭の確率）", "差", "差の95%区間"], rows,
                     title=f"候補案「{NAME}」: 残りの馬の3着以内の確率の誤差", note=note)

    @staticmethod
    def _pairs(race: CandidateRace, made: dict[str, Any]) -> list[tuple[float, float, float]]:
        """残りの馬ごとの（配り直した確率, 全頭の確率, 3着以内に来たら 1）。出走しなかった馬は入れない。"""
        full = made["全頭の3着以内の確率"]
        return [(float(spread), float(full[number]), 1.0 if int(number) in race.placed else 0.0)
                for number, spread in made["配り直した3着以内の確率"].items() if int(number) not in race.not_ran and number in full]

    @staticmethod
    def _error_row(name: str, rows: list[tuple]) -> list[Any]:
        if not rows:
            return [name, "-", "-", "-", "-"]
        now, raw = sum(row[2] for row in rows) / len(rows), sum(row[4] for row in rows) / len(rows)
        return [name, f"{now:.4f}", f"{raw:.4f}", f"{raw - now:+.4f}", _interval(PairedInterval().of(rows), "{:+.4f}")]

    def _changes(self, found: list[tuple[CandidateRace, dict[str, Any]]]) -> Table:
        changed = [(race, made) for race, made in found if made["型が変わる"]]
        moves = Counter(f"{made['今の型']} → {made['候補の型']}" for _, made in changed)
        heads = [self._heads_placed(race) for race, _ in changed]
        now = [race.settle(race.record.decision.stakes()) for race, _ in changed]
        other = [race.settle(TypedDecision.from_dict(made["候補の判断"]).stakes()) for race, made in changed]
        rows = [["型が変わるレース", f"{len(changed)}／{len(found)}", "・".join(f"{move} {count}" for move, count in sorted(moves.items())) or "-"],
                ["そのレースで1・2番人気が3着以内に来た頭数（平均）", f"{sum(heads) / len(heads):.2f}" if heads else "-", "2頭とも来れば 2.00"],
                ["今の決まりの買い目", *self._bets(now)], ["候補の買い目", *self._bets(other)]]
        return Table(["項目", "値", "内訳"], rows, title=f"候補案「{NAME}」: 型が変わるレース",
                     note="買い目は、型が変わるレースだけを、今の決まり（通知した買い目）と、候補の型で組み直した買い目で精算したもの。"
                          "出走しなかった馬を含む点は返還として、投資にも払戻にも入れない")

    @staticmethod
    def _heads_placed(race: CandidateRace) -> int:
        """1・2番人気のうち、3着以内に来た頭数。"""
        ranked = sorted((horse for horse in race.horses() if horse.get("popularity") is not None),
                        key=lambda horse: (horse["popularity"], horse["horse_no"]))
        return sum(1 for horse in ranked[:_HEADS] if int(horse["horse_no"]) in race.placed)

    @staticmethod
    def _bets(settled: list[tuple[int, int, int]]) -> list[str]:
        bought = [one for one in settled if one[0]]
        stake, back = sum(one[0] for one in bought), sum(one[1] for one in bought)
        rate = f"{back / stake:.1%}" if stake else "-"
        return [f"{len(bought)}レース買って {sum(1 for one in bought if one[1] > 0)}レース的中", f"{stake:,}円 → {back:,}円（回収率 {rate}）"]


def _interval(ends: tuple[float, float] | None, form: str) -> str:
    return "-" if ends is None else f"{form.format(ends[0])} 〜 {form.format(ends[1])}"
