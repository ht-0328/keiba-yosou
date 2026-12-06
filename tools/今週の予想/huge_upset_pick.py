"""3連複が超荒れの見込みのレースで買う組を選ぶ: 馬連 穴−強い人気馬 と、3連複 穴−◎○▲−消を除いた全頭。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from 今週の予想.forecast_columns import HORSE_NO, PLACE_ODDS_LOW, POPULARITY, PROBABILITY, TRIO_UPSET, WIN_ODDS
from 今週の予想.race_marks import RaceMarks

#: 3連複の荒れ具合（予想の JSON の ``trio_upset``。``TrioUpsetJudge`` が決めたもの）がこの値のレースだけ買う。
HUGE_UPSET = "超荒れ"
#: このレースで実際にやることの名前（型の狙いと並べて出す）。
HUGE_UPSET_AIM = "超荒れ狙い"
#: 穴: この人気より下（6番人気以下）で、予想の3着以内の確率 − 複勝オッズから見た3着以内率（差）がこの線以上の馬。
LONGSHOT_POPULARITY, LONGSHOT_EDGE = 6, 0.05
#: 強い人気馬: この人気まで（5番人気まで）で消でなく、差がこの線以上の馬。
FAVORITE_POPULARITY, STRONG_EDGE = 5, 0.0
#: 出走の頭数の下限（単勝と複勝のオッズがそろう馬の数。過去の確かめと同じ）。
MIN_FIELD = 8
#: 複勝オッズから見た3着以内率を、レースの中でそろえる合計（3着までの頭数）。
PLACES = 3
#: 3連複の2頭目にする印の数（◎○▲）。
HEADS = 3
#: 券種の名前（払戻を引くときの名前）。
QUINELLA, TRIO = "馬連", "3連複"
#: 穴の馬の言い換え（通知の理由に添える）。
LONGSHOT_WORDS = f"{LONGSHOT_POPULARITY}番人気以下で、予想が複勝オッズより来ると見ている馬"


@dataclass(frozen=True)
class HugeUpsetPick:
    """3連複が超荒れの見込みのレースで買う組。買わないレースは組が空で、超荒れのレースなら ``reason`` に買わない理由（超荒れでないレースは理由も空）。

    - 穴: ``LONGSHOT_POPULARITY`` 番人気以下で、予想の3着以内の確率が、複勝オッズから見た3着以内率より ``LONGSHOT_EDGE`` 以上高い馬。
      複勝オッズから見た3着以内率は、複勝の最低オッズの逆数を、レースの中で合計 ``PLACES`` になるようにそろえたもの（過去の確かめと同じ作り）。
    - 強い人気馬: ``FAVORITE_POPULARITY`` 番人気までで消でなく、予想の3着以内の確率が複勝オッズから見た3着以内率以上の馬。
    - 馬連 穴−強い人気馬（``quinellas``）と、3連複 穴−◎○▲−消を除いた全頭（``trios``）の両方を買う。強い人気馬がいなければ馬連は買わない。
    超荒れのレースでは、◎ か ○ を含む印の組（大荒れの買い目）も、印の人気薄だけの組も、過去のどの期間でも回収率 100% を割った。
    線の決め方は、設計書「買うレースと買い目を決める」08 の 2。

    例: 穴が 3・17、強い人気馬が 1・11、◎○▲ が 3・11・5 なら、馬連 1・11 − 3・17（4点）と 3連複 3・17 − 3・5・11 − 消を除いた全頭。
    """

    longshots: tuple[int, ...] = ()
    quinellas: tuple[tuple[int, ...], ...] = ()
    trios: tuple[tuple[int, ...], ...] = ()
    reason: str = ""

    @classmethod
    def of(cls, forecast: dict[str, Any], marks: RaceMarks) -> HugeUpsetPick:
        if forecast.get(TRIO_UPSET) != HUGE_UPSET or marks.top is None:
            return cls()
        horses = _priced(forecast)
        if len(horses) < MIN_FIELD:
            return cls(reason=f"3連複は{HUGE_UPSET}の見込みだが、{MIN_FIELD}頭以上で単勝と複勝のオッズがそろうレースだけ買う")
        edge = _edges(horses)
        dangers = set(marks.dangers)
        longshots = tuple(number for number, (popularity, _, _) in horses.items()
                          if popularity >= LONGSHOT_POPULARITY and edge.get(number, -1.0) >= LONGSHOT_EDGE)
        if not longshots:
            return cls(reason=f"3連複は{HUGE_UPSET}の見込みだが、穴（{LONGSHOT_WORDS}）がいない")
        favorites = [number for number, (popularity, _, _) in horses.items()
                     if popularity <= FAVORITE_POPULARITY and number not in dangers and edge.get(number, -1.0) >= STRONG_EDGE]
        heads = [marks.top, *marks.mates[:HEADS - 1]]
        rest = [number for number in horses if number not in dangers]
        quinellas = sorted({tuple(sorted((longshot, favorite))) for longshot in longshots for favorite in favorites if longshot != favorite})
        trios = sorted({tuple(sorted((longshot, head, other))) for longshot in longshots for head in heads for other in rest
                        if len({longshot, head, other}) == 3})
        return cls(longshots, tuple(quinellas), tuple(trios))

    @property
    def found(self) -> bool:
        """買う組があるか。"""
        return bool(self.quinellas or self.trios)


def _priced(forecast: dict[str, Any]) -> dict[int, tuple[int, float, float]]:
    """単勝と複勝のオッズがそろう馬: 馬番 →（人気, 予想の3着以内の確率, 複勝の最低オッズ）。馬番の順。"""
    found = {}
    for horse in forecast.get("horses") or []:
        number, popularity, probability = horse.get(HORSE_NO), horse.get(POPULARITY), horse.get(PROBABILITY)
        win, place = horse.get(WIN_ODDS), horse.get(PLACE_ODDS_LOW)
        if None in (number, popularity, probability, win, place) or not (float(win) > 0 and float(place) > 0):
            continue
        found[int(number)] = (int(popularity), float(probability), float(place))
    return dict(sorted(found.items()))


def _edges(horses: dict[int, tuple[int, float, float]]) -> dict[int, float]:
    """馬番 → 予想の3着以内の確率 − 複勝オッズから見た3着以内率（複勝の最低オッズの逆数を、合計 ``PLACES`` にそろえたもの）。"""
    support = {number: 1.0 / place for number, (_, _, place) in horses.items()}
    total = sum(support.values())
    return {number: probability - PLACES * support[number] / total for number, (_, probability, _) in horses.items()}
