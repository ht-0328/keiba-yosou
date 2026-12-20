"""3連複が超荒れの見込みのレースで買う組を選ぶ: 3連複 穴−◎○▲−大穴（単勝 20〜100倍の馬）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from 今週の予想.forecast_columns import TRIO_UPSET
from 今週の予想.longshot_odds import LONGSHOT_ODDS, is_longshot, win_odds
from 今週の予想.race_marks import RaceMarks
from 今週の予想.top3_view import place_edges, priced_horses
from 今週の予想.unrated_numbers import unrated_numbers

#: 3連複の荒れ具合（予想の JSON の ``trio_upset``。``TrioUpsetJudge`` が決めたもの）がこの値のレースだけ買う。
HUGE_UPSET = "超荒れ"
#: 穴: この人気より下（6番人気以下）で、予想の3着以内の確率 − 複勝オッズから見た3着以内率（差）がこの線以上の馬。
LONGSHOT_POPULARITY, LONGSHOT_EDGE = 6, 0.05
#: 3連複の3頭目にする大穴の、単勝の倍率の上限（この倍率未満。下限は大穴の線 ``LONGSHOT_ODDS``）。
THIRD_ODDS_LIMIT = 100.0
#: 出走の頭数の下限（単勝と複勝のオッズがそろう馬の数。過去の確かめと同じ）。
MIN_FIELD = 8
#: 3連複の2頭目にする印の数（◎○▲）。
HEADS = 3
#: 券種の名前（払戻を引くときの名前）。
TRIO = "3連複"
#: 穴の馬と、3頭目にする大穴の言い換え（通知の理由に添える）。
LONGSHOT_WORDS = f"{LONGSHOT_POPULARITY}番人気以下で、予想が複勝オッズより来ると見ている馬"
THIRD_WORDS = f"単勝 {LONGSHOT_ODDS:.0f}〜{THIRD_ODDS_LIMIT:.0f}倍の大穴"


def is_third(odds: float | None) -> bool:
    """単勝オッズ ``odds`` の馬を、3連複の3頭目にする大穴か（単勝 ``LONGSHOT_ODDS`` 倍以上 ``THIRD_ODDS_LIMIT`` 倍未満）。"""
    return is_longshot(odds) and odds < THIRD_ODDS_LIMIT


@dataclass(frozen=True)
class HugeUpsetPick:
    """3連複が超荒れの見込みのレースで買う組。買わないレースは組が空で、超荒れのレースなら ``reason`` に買わない理由（超荒れでないレースは理由も空）。

    - 穴: ``LONGSHOT_POPULARITY`` 番人気以下で、予想の3着以内の確率が、複勝オッズから見た3着以内率より ``LONGSHOT_EDGE`` 以上高い馬。
      複勝オッズから見た3着以内率は、複勝の最低オッズの逆数を、レースの中で合計 3 になるようにそろえたもの（``top3_view.place_edges``。過去の確かめと同じ作り）。
    - 3頭目: 単勝 ``LONGSHOT_ODDS`` 倍以上 ``THIRD_ODDS_LIMIT`` 倍未満の大穴（``is_third``。印の有無は問わない）。
    - 3連複 穴−◎○▲−3頭目（``trios``）を買う。同じ馬が2つの役を兼ねる組（穴が3頭目の倍率でもある、など）は、3頭が別の馬なら買う。
    - 消 と評価できない馬（``unrated_numbers``）は、穴にも3頭目にも入れない。複勝オッズから見た3着以内率をそろえる計算と頭数には入る（市場の側の値なので）。
    超荒れのレースでは、◎ か ○ を含む印の組（大荒れの買い目）も、印の人気薄だけの組も、過去のどの期間でも回収率 100% を割った。
    3頭目を消を除いた全頭にする形と、馬連 穴−強い人気馬 は、3頭目を大穴にする形より回収率が低かった。100倍以上の馬を3頭目に入れる形は、
    当たりが4年で1回だけだった。線の決め方は、設計書「買うレースと買い目を決める」08 の 2。

    例: 穴が 3・17、◎○▲ が 3・11・5、単勝 20〜100倍の馬が 9・14 なら、3連複 3・17 − 3・5・11 − 9・14（3頭が別の馬の組だけ）。
    """

    longshots: tuple[int, ...] = ()
    trios: tuple[tuple[int, ...], ...] = ()
    reason: str = ""

    @classmethod
    def of(cls, forecast: dict[str, Any], marks: RaceMarks) -> HugeUpsetPick:
        if forecast.get(TRIO_UPSET) != HUGE_UPSET or marks.top is None:
            return cls()
        horses = priced_horses(forecast)
        if len(horses) < MIN_FIELD:
            return cls(reason=f"3連複は{HUGE_UPSET}の見込みだが、{MIN_FIELD}頭以上で単勝と複勝のオッズがそろうレースだけ買う")
        edge = place_edges(horses)
        left_out = {*marks.dangers, *unrated_numbers(forecast)}
        longshots = tuple(number for number, (popularity, _, _) in horses.items()
                          if popularity >= LONGSHOT_POPULARITY and number not in left_out and edge.get(number, -1.0) >= LONGSHOT_EDGE)
        if not longshots:
            return cls(reason=f"3連複は{HUGE_UPSET}の見込みだが、穴（{LONGSHOT_WORDS}）がいない")
        odds = win_odds(forecast)
        heads = [marks.top, *marks.mates[:HEADS - 1]]
        thirds = [number for number in horses if number not in left_out and is_third(odds.get(number))]
        trios = sorted({tuple(sorted((longshot, head, third))) for longshot in longshots for head in heads for third in thirds
                        if len({longshot, head, third}) == 3})
        if not trios:
            return cls(longshots, reason=f"3連複は{HUGE_UPSET}の見込みだが、穴と ◎○▲ のほかに、3頭目にする{THIRD_WORDS}がいない")
        return cls(longshots, tuple(trios))

    @property
    def found(self) -> bool:
        """買う組があるか。"""
        return bool(self.trios)
