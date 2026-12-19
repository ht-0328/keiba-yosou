"""レースの型: 的中狙い・高配当狙い・期待値狙い のどれかを、消 を除いて出し直した3着以内の確率と、3連複の荒れ具合の予測から決める。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from yosou.review import names

from 今週の予想.corrected_win import corrected_shares
from 今週の予想.danger_first import DangerFirst
from 今週の予想.forecast_columns import HORSE_NO, POPULARITY, TRIO_UPSET
from 今週の予想.top3_view import top3_without
from 今週の予想.unrated_numbers import unrated_numbers

#: 型の名前（狙い）。
HIT, UPSET, VALUE = "的中狙い", "高配当狙い", "期待値狙い"
#: 買い目の出ないレースで、型のあとに出す字。
SKIP = "見送り"
#: 型を並べる順（その日の成績の行の順）。
KINDS: tuple[str, ...] = (HIT, UPSET, VALUE)
#: 的中狙いにする線: 人気上位 ``HIT_HEADS`` 頭の3着以内の確率の合計がこの値以上か、1番人気の3着以内の確率が ``HIT_SOLO_LINE`` 以上。
HIT_HEADS = 2
HIT_TOTAL_LINE = 1.30
HIT_SOLO_LINE = 0.75
#: 高配当狙いにする3連複の荒れ具合（予想の JSON の ``trio_upset``。``TrioUpsetJudge`` が決めたもの）。
UPSET_LEVELS: tuple[str, ...] = ("大荒れ", "超荒れ")
#: 的中狙いの型の文の終わり（買い目の出ないレースと、重賞の買い目だけが出るレース）。
_HIT_SKIPPED = "人気上位で決まる見込みで、配当が見合わないので買い目は出さない"
_HIT_BOUGHT = "人気上位で決まる見込みで、配当が見合わないので印の買い目は出さない"
#: 3連複の荒れ具合のいちばん下の区分（「固いの見込み」とは言わないので、言い方を分ける）。
_SOLID = "固い"


@dataclass(frozen=True)
class RaceType:
    """1レースの型。先に当てはまったものに決める（1レースは1つの型だけ）。確率は、消（``DangerFirst``）を除いた残りの馬で出し直した値を使う。

    - 的中狙い: 人気上位の馬が強く、その馬たちで決まると見えるレース。1・2番人気の3着以内の確率の合計が ``HIT_TOTAL_LINE`` 以上か、
      1番人気の3着以内の確率が ``HIT_SOLO_LINE`` 以上。その馬が 消 か 注 止まり（AI かロジックが疑った馬）か、評価できない馬
      （``unrated_numbers``。確率がほぼオッズをなぞるだけの馬）なら、的中狙いにしない。
      的中狙いのレースは印の買い目を出さない（印の形で買うと、過去のどの期間でも回収率が 100% を割った）。平地の重賞だけは、重賞の買い目を出す。
    - 高配当狙い: 的中狙いでなく、3連複の荒れ具合が ``UPSET_LEVELS``（大荒れ・超荒れ）の見込み。
    - 期待値狙い: どちらでもない。
    直した1着の確率（``public_rule`` の ``corrected``）が無い予想は判定できない（``kind`` が None。木曜・前日の予想など）。
    ``strong`` は的中狙いの根拠の馬（人気の順）、``heads_rate`` は1・2番人気の3着以内の確率の合計（どちらかが疑われた馬なら None）、
    ``solo_rate`` は1番人気の3着以内の確率（同じく None）、``level`` は3連複の荒れ具合、``unrated_heads`` は1・2番人気のうち評価できない馬。
    線の決め方と過去の成績は、設計書「買うレースと買い目を決める」08 の 2 の「レースの型と買い目」。

    ``of`` の ``redistribute`` を偽にすると、消 の馬の確率を残りの馬に配らず、全頭で出したままの確率で線と比べる（消 の馬を疑う扱いと、
    残りの頭数の数え方は同じ）。通知には使わず、候補案として並べて記録するためのもの（``FullFieldTypeCandidate``）。

    例: 1・2番人気の3着以内の確率が 0.72・0.61 なら合計 1.33 で的中狙い。合計 1.05 で3連複が大荒れの見込みなら高配当狙い。中荒れなら期待値狙い。
    """

    kind: str | None
    strong: tuple[int, ...] = ()
    heads_rate: float | None = None
    solo_rate: float | None = None
    level: str | None = None
    reason: str = ""
    unrated_heads: tuple[int, ...] = ()

    @classmethod
    def of(cls, forecast: dict[str, Any], danger: DangerFirst | None = None, redistribute: bool = True) -> RaceType:
        danger = danger if danger is not None else DangerFirst.of(forecast)
        level = forecast.get(TRIO_UPSET)
        level = str(level) if isinstance(level, str) else None
        if len(corrected_shares(forecast, danger.dangers)) < 2:
            return cls(None, level=level, reason=_missing_reason(forecast))
        rates = top3_without(forecast, danger.dangers) if redistribute else _raw_rates(forecast, danger.dangers)
        unrated = unrated_numbers(forecast)
        doubted = {*danger.dangers, *danger.held, *unrated}
        favorites = _by_popularity(forecast)
        heads = favorites[:HIT_HEADS]
        unrated_heads = tuple(number for number in heads if number in unrated)
        heads_rate = (sum(rates.get(number, 0.0) for number in heads)
                      if len(heads) == HIT_HEADS and not doubted & set(heads) and len(rates) >= HIT_HEADS + 2 else None)
        solo_rate = rates.get(favorites[0], 0.0) if favorites and favorites[0] not in doubted and len(rates) >= 3 else None
        if heads_rate is not None and heads_rate >= HIT_TOTAL_LINE:
            return cls(HIT, tuple(heads), heads_rate, solo_rate, level)
        if solo_rate is not None and solo_rate >= HIT_SOLO_LINE:
            return cls(HIT, (favorites[0],), heads_rate, solo_rate, level)
        return cls(UPSET if level in UPSET_LEVELS else VALUE, (), heads_rate, solo_rate, level, unrated_heads=unrated_heads)

    @property
    def judged(self) -> bool:
        return self.kind is not None

    @property
    def aim(self) -> str:
        """狙い（型の名前と同じ。例 ``的中狙い``）。判定できなければ空。"""
        return self.kind or ""

    def text(self, bought: bool = True, *, graded: bool = False) -> str:
        """通知の1行。買い目の出るレースは型（例 ``型: 期待値狙い（1・2番人気の3着以内の確率の合計 1.05・3連複は中荒れの見込み）``）、
        平地の重賞は型のあとに「勝負」、ほかの買い目が出ないレースは「見送り」と書く。
        かっこの中は、型を決めるのに使った数。的中狙いで買い目の出るレース（平地の重賞）は、印の買い目を出さないことだけを言う。"""
        kind = self.kind or "判定できない"
        reason = self._materials(bought) if self.judged else self.reason
        if graded:
            return f"型: {kind} → {names.MATCH}（重賞。{reason}）"
        doing = f"{kind} → {SKIP}" if self.judged and not bought else kind
        return f"型: {doing}（{reason}）"

    def _materials(self, bought: bool = False) -> str:
        """型を決めるのに使った数の言い方。"""
        level = _level_words(self.level)
        ending = _HIT_BOUGHT if bought else _HIT_SKIPPED
        if self.kind == HIT and len(self.strong) == 1:
            return f"1番人気の {self.strong[0]} の3着以内の確率 {self.solo_rate:.0%}（{HIT_SOLO_LINE:.0%} 以上）。{ending}"
        if self.kind == HIT:
            return (f"1・2番人気の {'・'.join(str(number) for number in self.strong)} の3着以内の確率の合計 {self.heads_rate:.2f}"
                    f"（{HIT_TOTAL_LINE:.2f} 以上）。{ending}")
        if self.heads_rate is not None:
            return f"1・2番人気の3着以内の確率の合計 {self.heads_rate:.2f}・{level}"
        if self.unrated_heads:
            return f"1・2番人気に評価できない馬（{'・'.join(str(number) for number in self.unrated_heads)}）がいる・{level}"
        return f"1・2番人気に 消 か 注 の馬がいる・{level}"


def _raw_rates(forecast: dict[str, Any], excluded: tuple[int, ...]) -> dict[int, float]:
    """馬番 → 予想の3着以内の確率（全頭で出したままの値）。``excluded``（消 の馬）は入れないが、その馬の確率を残りの馬に配らない。"""
    return {number: rate for number, rate in top3_without(forecast).items() if number not in excluded}


def _level_words(level: str | None) -> str:
    """3連複の荒れ具合の言い方（例 ``3連複は中荒れの見込み``・``3連複は固い見込み``）。"""
    if not level:
        return "3連複の荒れ具合の予測が無い"
    return f"3連複は{level}見込み" if level == _SOLID else f"3連複は{level}の見込み"


def _by_popularity(forecast: dict[str, Any]) -> list[int]:
    """馬番を人気の順に（同じ人気は馬番の小さい順。人気の無い馬は入らない。消 の馬も入る）。"""
    found = {int(horse[HORSE_NO]): int(horse[POPULARITY]) for horse in forecast.get("horses") or []
             if horse.get(HORSE_NO) is not None and isinstance(horse.get(POPULARITY), (int, float)) and not isinstance(horse.get(POPULARITY), bool)}
    return sorted(found, key=lambda number: (found[number], number))


def _missing_reason(forecast: dict[str, Any]) -> str:
    """直した1着の確率が無い理由。"""
    if forecast.get("timing") != "当日":
        return "当日の予想で判定する"
    judged = forecast.get("public_rule") or {}
    return str(judged.get("reason") or "直した1着の確率が予想に入っていない（前の版の予想）")
