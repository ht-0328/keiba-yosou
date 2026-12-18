"""候補案: 印はそのままで、複勝を買うかどうかだけを、複勝の期待値で別に決める。"""

from __future__ import annotations

from typing import Any

from 今週の予想.forecast_columns import HORSE_NO, PLACE_ODDS_HIGH, PLACE_ODDS_LOW, PROBABILITY, UNRATED
from 今週の予想.mark_rule import TOP_MARK, VALUE_MARK
from 今週の予想.type_bets import PLACE, STAR_PLACE_YEN, TOP_PLACE_YEN
from 今週の予想.typed_forecast import TypedForecast

#: 候補案の名前（通知の記録の「候補案」の鍵）。
NAME = "複勝だけ別に決める"
#: 案の説明。
PLAN = "印（◎ と ☆）はそのままで、複勝を買うかどうかだけを、3着以内の確率 × 複勝の最低オッズ（線以上で買う）で決める"
#: 複勝を買う線（3着以内の確率 × 複勝の最低オッズ。最低オッズで見るので、控えめな見積もり）。
PLACE_VALUE_LINE = 1.0
#: 複勝が3着まで払い戻される頭数と、2着まで払い戻される頭数（これより少ないと複勝の発売が無い）。
THREE_PLACES_FIELD, TWO_PLACES_FIELD = 8, 5
#: 買わない理由。
NO_PLACE_SALE = "複勝の発売が無い頭数"
TWO_PLACES = "払戻が2着までのレース（3着以内の確率しか無いので判定しない）"
NO_MATERIAL = "3着以内の確率か複勝オッズが無い"
UNRATED_HORSE = "評価できない馬"
BELOW_LINE = "複勝の期待値が線に届かない"


class PlaceOnlyCandidate:
    """今の決まりは、◎ の複勝を ◎ の単勝の期待値（直した1着の確率 × 単勝オッズ）で、☆ の複勝を ☆ の単勝の期待値で、単勝と一緒に決める
    （勝ち切りにくい馬と、3着以内に来にくい馬を同じに扱う）。この候補案は、印と、複勝のほかの券種はそのままで、複勝だけを複勝の材料で決める。

    ``of`` は、同じ予想で、◎ と ☆ の馬ごとに、今の複勝の金額と候補の複勝の金額を並べた記録を返す（通知には出さない）。
    - 見る確率は、払戻の対象の着順に入る確率。8頭以上は3着以内の確率（全頭で出したままの値）。5〜7頭は2着までしか払い戻されず、
      2着以内の確率が無いので、判定しない（買わない）。
    - ``期待値（最低オッズ）`` が ``PLACE_VALUE_LINE`` 以上なら買う。金額は今の決まりと同じ（◎ は ``TOP_PLACE_YEN``、☆ は ``STAR_PLACE_YEN``）。
    - ``期待値（最低と最高の中央）`` は、比べるための参考（買うかどうかには使わない）。

    例: 12頭で ◎ 5 の3着以内の確率 0.45・複勝 2.4〜3.1 倍なら、期待値（最低オッズ）1.08 で買う（1,000円）。0.30 なら 0.72 で買わない。
    """

    def of(self, forecast: dict[str, Any], current: TypedForecast) -> dict[str, Any]:
        horses = {int(horse[HORSE_NO]): horse for horse in forecast.get("horses") or [] if horse.get(HORSE_NO) is not None}
        places = _places(len(horses))
        bought = {int(combo): yen for ticket_type, combo, yen in current.bets.tickets if ticket_type == PLACE}
        targets = [(mark, number) for number, mark in current.marks.items() if mark in (TOP_MARK, VALUE_MARK)]
        return {"案": PLAN, "線": PLACE_VALUE_LINE, "頭数": len(horses), "払戻の対象の着順": places, "型": current.race_type.kind,
                "馬": [self._horse(mark, number, horses[number], places, bought.get(number, 0)) for mark, number in targets if number in horses]}

    @staticmethod
    def _horse(mark: str, number: int, horse: dict[str, Any], places: int, now_yen: int) -> dict[str, Any]:
        rate, low, high = _number(horse.get(PROBABILITY)), _number(horse.get(PLACE_ODDS_LOW)), _number(horse.get(PLACE_ODDS_HIGH))
        ready = rate is not None and low is not None and low > 0
        value = rate * low if ready else None
        middle = rate * (low + high) / 2.0 if ready and high is not None else None
        reason = _reason(places, ready, bool(horse.get(UNRATED)), value)
        yen = 0 if reason else (TOP_PLACE_YEN if mark == TOP_MARK else STAR_PLACE_YEN)
        return {"印": mark, "馬番": number, "3着以内の確率": rate, "複勝オッズ（最低）": low, "複勝オッズ（最高）": high,
                "期待値（最低オッズ）": value, "期待値（最低と最高の中央）": middle, "今の複勝の金額": now_yen, "候補の複勝の金額": yen,
                "候補が買わない理由": reason}


def _places(field: int) -> int:
    """複勝が払い戻される着順の数（8頭以上は 3、5〜7頭は 2、4頭以下は発売が無いので 0）。"""
    if field >= THREE_PLACES_FIELD:
        return 3
    return 2 if field >= TWO_PLACES_FIELD else 0


def _reason(places: int, ready: bool, unrated: bool, value: float | None) -> str:
    """候補が複勝を買わない理由（買うなら空）。"""
    if places == 0:
        return NO_PLACE_SALE
    if places == 2:
        return TWO_PLACES
    if unrated:
        return UNRATED_HORSE
    if not ready:
        return NO_MATERIAL
    return "" if value >= PLACE_VALUE_LINE else BELOW_LINE


def _number(value: Any) -> float | None:
    """数ならその値、数でなければ None（真偽は数にしない）。"""
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value == value else None
