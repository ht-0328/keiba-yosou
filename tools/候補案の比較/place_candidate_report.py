"""候補案「複勝だけ別に決める」を、今の決まりと同じレースで比べる表を作る。"""

from __future__ import annotations

from typing import Any

from 共通.render import Table

from 今週の予想.place_only_candidate import NAME
from 今週の予想.type_bets import PLACE

from 候補案の比較.candidate_race import CandidateRace
from 候補案の比較.paired_interval import PairedInterval


class PlaceCandidateReport:
    """``build`` は、◎ と ☆ の馬ごとの複勝を、今の決まり（単勝の期待値で単勝と一緒に決める）と候補（複勝の期待値で別に決める）で数えた表を返す。
    行は 今の決まり・候補・両方が買った馬・今だけが買った馬・候補だけが買った馬。差（候補 − 今）の95%区間は、開催日ごとにまとめて選び直す。
    出走しなかった馬の複勝は返還として、どちらにも数えない。複勝のほかの券種は、どちらの案でも同じなので数えない。
    """

    def build(self, races: list[CandidateRace]) -> list[Table]:
        horses = [(race, horse) for race in races for horse in (race.candidate(NAME) or {}).get("馬", [])
                  if int(horse["馬番"]) not in race.not_ran]
        settled = [(race.day, *self._settle(race, horse)) for race, horse in horses]
        now = [(stake, back) for _, stake, back, _, _ in settled]
        other = [(stake, back) for _, _, _, stake, back in settled]
        both = [(pair, other[index]) for index, pair in enumerate(now) if pair[0] and other[index][0]]
        rows = [self._row("今の決まり", now), self._row("候補", other), self._row("両方が買った馬（今の金額）", [pair for pair, _ in both]),
                self._row("今だけが買った馬", [pair for index, pair in enumerate(now) if pair[0] and not other[index][0]]),
                self._row("候補だけが買った馬", [pair for index, pair in enumerate(other) if pair[0] and not now[index][0]])]
        rate = PairedInterval().of([(day, a, b, c, d) for day, a, b, c, d in settled])
        hit = PairedInterval().of([(day, float(a > 0), float(b > 0), float(c > 0), float(d > 0)) for day, a, b, c, d in settled])
        note = (f"◎ と ☆ の馬 {len(horses)}頭（{len({race.rid for race, _ in horses})}レース）。"
                f"回収率の差（候補 − 今）の95%区間は {_interval(rate, '{:+.1%}')}、当たった割合の差の95%区間は {_interval(hit, '{:+.1%}')}。"
                "区間の下の端が 0 より大きければ、候補のほうがよいと言える。払戻が2着までのレースと材料の無い馬は、候補は買わない")
        return [Table(["買い方", "買った馬", "当たった馬", "当たった割合", "投資", "払戻", "回収率"], rows, title=f"候補案「{NAME}」: ◎ と ☆ の複勝", note=note)]

    @staticmethod
    def _settle(race: CandidateRace, horse: dict[str, Any]) -> tuple[int, int, int, int]:
        """（今の投資, 今の払戻, 候補の投資, 候補の払戻）。"""
        combo = f"{int(horse['馬番']):02d}"
        now = race.settle([(PLACE, combo, int(horse["今の複勝の金額"]))]) if horse["今の複勝の金額"] else (0, 0, 0)
        other = race.settle([(PLACE, combo, int(horse["候補の複勝の金額"]))]) if horse["候補の複勝の金額"] else (0, 0, 0)
        return now[0], now[1], other[0], other[1]

    @staticmethod
    def _row(name: str, pairs: list[tuple[int, int]]) -> list[Any]:
        bought = [pair for pair in pairs if pair[0]]
        stake, back, hits = sum(pair[0] for pair in bought), sum(pair[1] for pair in bought), sum(1 for pair in bought if pair[1] > 0)
        return [name, len(bought), hits, f"{hits / len(bought):.1%}" if bought else "-", f"{stake:,}円", f"{back:,}円",
                f"{back / stake:.1%}" if stake else "-"]


def _interval(ends: tuple[float, float] | None, form: str) -> str:
    return "まだ出せない" if ends is None else f"{form.format(ends[0])} 〜 {form.format(ends[1])}"
