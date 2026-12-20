"""型を持つ重賞の重賞特化予想: その重賞の型で補正した確率から、軸（◎）・相手（○▲△△）・☆・注 と 消 を決める。"""

from __future__ import annotations

from typing import Any

import duckdb
import pandas as pd

from 今週の予想.forecast_columns import HORSE_NO, POPULARITY, UNRATED, WIN_ODDS
from 今週の予想.longshot_odds import LONGSHOT_ODDS
from 今週の予想.mark_rule import NOTE_MARK, TOP_MARK, VALUE_MARK
from 今週の予想.race_marks import MATE_MARKS
from 今週の予想.stakes_sign_book import StakesSignBook
from 今週の予想.stakes_sign_model import BASE_WIN, TOP3, WIN, StakesSignModel
from 今週の予想.stakes_sign_repository import StakesSignRepository
from 今週の予想.stakes_sign_set import DANGER_COUNT, WIN_COUNT, StakesSignSet

#: 消 にする人気（この人気以内）と、危険の合図の数（この数以上）。
DROP_POPULARITY, DROP_SIGNS = 3, 2


class StakesSignForecast:
    """重賞の型（``StakesSignBook``）のある平地の重賞で、前走の経路で補正した順位（``StakesForecast``）の代わりに使う順位。

    役割ごとに別の物差しで決める（期待値や1つの点の高い順ではない）。

    - 消: ``DROP_POPULARITY`` 番人気以内で、危険の合図が ``DROP_SIGNS`` 個以上の馬。順位に入れない（印にも買い目にも入らない）。
    - ◎（軸）: 消 を除いて、補正した1着の確率が一番高い馬。
    - ○▲△△（相手）: ◎ と 消 を除いて、補正した3着以内の確率の高い順に4頭。
    - ☆: 大穴（単勝 ``LONGSHOT_ODDS`` 倍以上。ほかの予想の ☆ と同じ線）で、穴の型に当てはまり、来ない型に当てはまらない馬のうち、
      3着以内の確率が一番高い馬（いなければ付けない）。
    - 注: 残りで3着以内の確率が一番高い馬（☆ がいなければ2頭）。
    順位は ◎・○・▲・△・△・☆・注 のあとに、残りを3着以内の確率の高い順に並べる。上から7頭に印が付く。
    評価できない馬と、単勝オッズ・人気の無い馬は順位に入れない。型の無い重賞・過去の開催が足りない重賞・オッズのそろわない予想は None
    （呼ぶ側は前走の経路で補正した順位のままにする）。

    ``build`` の返す辞書: ``name``（重賞の呼び名）・``editions``（学習に使った開催の数）・``weights``（学んだ重み）・
    ``rows``（順位。1行 = 1頭。``horse_no``・``mark``・``score``（3着以内の確率）・``win``・``base_win``・``win_signs``・``danger_signs``・``signs``
    と、前走の経路の順位と同じ形にそろえる ``starts``・``adjustment``）・``dropped``（消。``horse_no`` と ``reason``）。

    例: 1番人気が危険の合図2個なら 消。残りで1着の確率が一番高い4番人気が ◎ になる。
    """

    def __init__(self, book: StakesSignBook | None = None) -> None:
        self._book = book or StakesSignBook()

    def build(self, con: duckdb.DuckDBPyConnection, forecast: dict[str, Any]) -> dict[str, Any] | None:
        runners, stakes_no = StakesSignRepository(con).read(forecast["rid"])
        signs = self._book.of(stakes_no)
        if signs is None:
            return None
        return self.rank(forecast, runners, signs)

    @staticmethod
    def rank(forecast: dict[str, Any], runners: pd.DataFrame, signs: StakesSignSet) -> dict[str, Any] | None:
        """``runners`` は ``StakesSignRepository.read`` の表（今回の出走馬と過去の開催）。"""
        live = {int(horse[HORSE_NO]): horse for horse in forecast["horses"] if horse.get(HORSE_NO) is not None and not horse.get(UNRATED)
                and horse.get(WIN_ODDS) and horse.get(POPULARITY)}
        counted = signs.counted(runners)
        today = counted[counted["is_target"] & counted["horse_no"].isin(live)].copy()
        if len(today) < 2:
            return None
        model = StakesSignModel(signs)
        past = counted[~counted["is_target"]]
        if not model.fit(past):
            return None
        today["win_odds"] = today["horse_no"].map(lambda number: float(live[int(number)][WIN_ODDS]))
        today["popularity"] = today["horse_no"].map(lambda number: int(live[int(number)][POPULARITY]))
        today = model.predict(today)
        dropped = today[(today["popularity"] <= DROP_POPULARITY) & (today[DANGER_COUNT] >= DROP_SIGNS)]
        kept = today[~today["horse_no"].isin(dropped["horse_no"])]
        by_place = kept.sort_values([TOP3, "horse_no"], ascending=[False, True], kind="stable")
        axis = int(kept.sort_values([WIN, "horse_no"], ascending=[False, True], kind="stable")["horse_no"].iloc[0])
        mates = [int(number) for number in by_place["horse_no"] if int(number) != axis][:len(MATE_MARKS)]
        used = {axis, *mates}
        fits = kept[(kept["win_odds"] >= LONGSHOT_ODDS) & kept[[label for label, _ in signs.longshot]].any(axis=1)
                    & ~kept[[label for label, _ in signs.fade]].any(axis=1)]
        star = next((int(number) for number in by_place["horse_no"] if int(number) in set(fits["horse_no"]) and int(number) not in used), None)
        used |= {star} if star is not None else set()
        rest = [int(number) for number in by_place["horse_no"] if int(number) not in used]
        notes = rest[:1 if star is not None else 2]
        marks = {axis: TOP_MARK, **dict(zip(mates, MATE_MARKS)), **({star: VALUE_MARK} if star is not None else {}),
                 **{number: NOTE_MARK for number in notes}}
        order = [axis, *mates, *([star] if star is not None else []), *rest]
        by_no = today.set_index(today["horse_no"].astype(int))
        rows = [{HORSE_NO: number, "mark": marks.get(number, ""), "score": float(by_no.loc[number, TOP3]), "win": float(by_no.loc[number, WIN]),
                 "base_win": float(by_no.loc[number, BASE_WIN]), WIN_COUNT: int(by_no.loc[number, WIN_COUNT]),
                 DANGER_COUNT: int(by_no.loc[number, DANGER_COUNT]), "signs": signs.words(by_no.loc[number]),
                 "prev_key": "", "starts": 0, "adjustment": 0.0} for number in order]
        out = [{HORSE_NO: int(row["horse_no"]), "reason": _drop_reason(signs, row)} for _, row in dropped.sort_values("horse_no").iterrows()]
        return {"name": signs.name, "editions": int(past["race_id"].nunique()), "weights": model.weights, "rows": rows, "dropped": out}


def _drop_reason(signs: StakesSignSet, row: pd.Series) -> str:
    """消 にした理由。当てはまった危険の合図を並べる。"""
    hit = "・".join(label for label, _ in signs.danger if row[label] == 1)
    return f"{int(row['popularity'])}番人気で、{signs.name} の危険の合図が {int(row[DANGER_COUNT])}個（{hit}）"
