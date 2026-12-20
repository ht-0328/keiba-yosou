"""中央の平地重賞で、同じ重賞への前走経路を使って3着以内を狙う順位を出す。"""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

import duckdb
import pandas as pd

from 共通 import facts
from 共通.stakes import NO_PREV_KEY
from yosou.shared.feature.history.distance_change_tendency import SHRINK_STAKES
from yosou.shared.feature.odds import TOP3_RATE, MarketPlaces
from yosou.shared.repository import StakesTendencyRepository, TargetScope

from 今週の予想.forecast_columns import HORSE_ID, HORSE_NO, PROBABILITY, UNRATED

_ENTRIES = "stakes_forecast_entries"
#: 予想の結果の、重賞の型で順位を作ったときの欄（重賞の呼び名・学習に使った開催の数・重み・消）。型の無い重賞には無い。
SIGNS = "stakes_signs"
#: 予想の結果の、重賞の型の補正が失敗したときの欄（失敗の中身。順位は前走の経路のまま）。
SIGNS_ERROR = "stakes_signs_error"
#: 印を付ける頭数: 軸の ◎ と、その相手（○▲△△注注）。重賞の買い目は、この馬だけで組む。
MARKED = 7


class StakesForecast:
    """当日の3着以内の予想に、同じ重賞に同じ前走から来た馬の過去の実績を加味する。

    人気馬が多い経路を二重に評価しないよう、過去の単勝オッズから見た3着以内率との差を数える。
    少数例は距離変更の傾向と同じ強さで差を0に寄せる。点は順位専用で、確率・期待値には使わない。
    """

    def build(self, con: duckdb.DuckDBPyConnection, forecast: dict[str, Any], dangers: tuple[int, ...]) -> list[dict[str, Any]]:
        horses = [horse for horse in forecast["horses"] if horse.get(HORSE_NO) is not None and horse[HORSE_NO] not in dangers
                  and not horse.get(UNRATED) and horse.get(PROBABILITY) is not None]
        if not horses:
            return []
        entries = pd.DataFrame({"race_id": forecast["rid"], "race_date": forecast["header"]["日付"],
                                "horse_id": [horse[HORSE_ID] for horse in horses]})
        # 過去の開催の出走馬は事実表から読む。ふだんの予想では先に作ってあるので、ここでは何もしない。
        facts.ensure_facts(con)
        con.register(_ENTRIES, entries)
        try:
            # 同じ特別競走番号で、対象の開催日より前に走った全頭と、今回の各馬の前走の鍵。
            runners = StakesTendencyRepository(con).read(TargetScope.of_table(_ENTRIES))
        finally:
            con.unregister(_ENTRIES)
        return self.rank(horses, runners)

    @staticmethod
    def rank(horses: list[dict[str, Any]], runners: pd.DataFrame) -> list[dict[str, Any]]:
        # DB から返る行の並びは毎回変わる。足し算の端数で点が変わらないよう、行の順をそろえる。
        runners = runners.sort_values(["race_id", "horse_id"], kind="stable", ignore_index=True)
        routes = runners.loc[runners["is_target"]].set_index("horse_id")["prev_key"].to_dict()
        past = runners.loc[~runners["is_target"]].copy()
        # 市場の見立ては全頭で計算する。単勝オッズが欠けた開催は丸ごと外す。
        valid = past["win_odds"].gt(0).fillna(False)
        past = past[valid.groupby(past["race_id"]).transform("all")]
        adjustments = {}
        if not past.empty:
            market = MarketPlaces().of(past)[TOP3_RATE]
            placed = past["finish"].between(1, 3).fillna(False).astype(float)
            for route, excess in (placed - market).groupby(past["prev_key"]):
                if route != NO_PREV_KEY:
                    adjustments[route] = (int(excess.count()), float(excess.sum() / (excess.count() + SHRINK_STAKES)))
        ranked = []
        for horse in horses:
            route = routes.get(horse[HORSE_ID], NO_PREV_KEY)
            starts, adjustment = adjustments.get(route, (0, 0.0))
            ranked.append({HORSE_NO: horse[HORSE_NO], "score": horse[PROBABILITY] + adjustment,
                           "prev_key": route, "starts": starts, "adjustment": adjustment})
        return sorted(ranked, key=lambda row: (-row["score"], row[HORSE_NO]))


def marked_order(forecast: dict[str, Any], left_out: Collection[int]) -> list[int]:
    """重賞特化予想の順位の上から、印を付ける馬の馬番（先頭が軸の ◎、続きがその相手。``MARKED`` 頭まで）。
    ``left_out``（消 の馬と評価できない馬）は入れない。順位の無い予想は空。
    重賞の型で作った順位（``SIGNS`` のある予想）は、型の 消 と評価できない馬をはじめから除いてあるので、``left_out`` を見ない
    （今までの予想の 消 は、型のある重賞の重賞特化予想には使わない。``sign_dangers``）。"""
    left_out = () if forecast.get(SIGNS) else left_out
    order = [int(row[HORSE_NO]) for row in forecast.get("stakes_forecast") or () if int(row[HORSE_NO]) not in left_out]
    return order[:MARKED]


def sign_dangers(forecast: dict[str, Any], dangers: Collection[int]) -> tuple[int, ...]:
    """重賞特化予想の印と買い目で 消 として扱う馬。重賞の型で順位を作った予想は型の 消（人気馬で危険の合図の多い馬）、
    ほかの予想は ``dangers``（今までの予想の 消）。"""
    signs = forecast.get(SIGNS)
    return tuple(int(row[HORSE_NO]) for row in signs["dropped"]) if signs else tuple(int(number) for number in dangers)


def stakes_note(forecast: dict[str, Any]) -> str:
    """通知とまとめに添える、重賞特化予想の上位3頭。"""
    ranked = forecast.get("stakes_forecast") or []
    if not ranked:
        return ""
    top = "・".join(str(horse[HORSE_NO]) for horse in ranked[:3])
    if signs := forecast.get(SIGNS):
        out = "・".join(str(row[HORSE_NO]) for row in signs["dropped"])
        return f"重賞特化予想（{signs['name']} の型）の上位は {top}（軸は {ranked[0][HORSE_NO]}）" + (f"、消 は {out}" if out else "")
    basis = "3着以内の予想に同じ重賞の前走別実績を反映" if any(horse["starts"] for horse in ranked) else "同じ前走の実績がなく3着以内の予想順"
    failed = sign_failure(forecast)
    return f"重賞特化予想の上位は {top}（{basis}）" + (f"。{failed}" if failed else "")


def sign_failure(forecast: dict[str, Any]) -> str:
    """重賞の型の補正が失敗した予想に添える言葉（失敗していなければ空）。順位は前走の経路のまま。"""
    return f"重賞の型の補正は失敗したので使っていない（{forecast[SIGNS_ERROR]}）" if forecast.get(SIGNS_ERROR) else ""
