"""最初に 消 を決める: 危険な人気馬の予想（AI）が消した馬を独自ロジックで確かめ、最終の 消 と、ひも止まり（注）の馬に分ける。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from 今週の予想.danger_cancel_logic import DangerCancelLogic
from 今週の予想.forecast_columns import (
    DANGER_LINE,
    DANGER_SCORE,
    HORSE_NO,
    MARKET_OUT,
    MARKET_WIN,
    OUT_PROBABILITY,
    POPULARITY,
    UNRATED,
    WIN_PROBABILITY,
)
from 今週の予想.own_view import own_top3_rank
from 今週の予想.top3_view import place_edges, priced_horses

#: 独自ロジックが 消 の候補にする人気（1〜3番人気）と、予想の3着以内の確率 − 複勝オッズから見た3着以内率 の線（この値以下）。
LOGIC_POPULARITY = 3
EDGE_LINE = -0.05
#: 独自ロジックの確認: 見立ての3着以内の確率がこの順位以下か、差がこの値以下（確認の取れない馬はふつうの馬のまま）。
LOGIC_VIEW_RANK = 4
STRONG_EDGE_LINE = -0.10
#: 相手の重い印（○▲△△）にしない線: この人気以内で、見立ての3着以内の確率がこの順位以下の馬は 注 止まり。
BARRED_POPULARITY = 3
BARRED_VIEW_RANK = 6


@dataclass(frozen=True)
class DangerFirst:
    """型・印・買い目より先に決める、消 と ひも止まりの馬。消 にした馬は、印にも買い目にも入れない（消したら消し）。

    流れ:
    1. AI が消す: 危険な人気馬の予想（予想「人気馬が4着以下になるかを予想」）の危険度が人気帯の線以上の馬（1レースに何頭いてもよい）。
    2. 独自ロジックが確かめる: その馬の1着の予想が市場の見立て以上なら（``DangerCancelLogic``）、消 にせず 注 止まりにする（``revived``）。
    3. 独自ロジックが足す 消: ``LOGIC_POPULARITY`` 番人気以内で、予想の3着以内の確率が複勝オッズから見た率より ``EDGE_LINE`` 以上低く、
       見立てでも3着以内が ``LOGIC_VIEW_RANK`` 位以下（または差が ``STRONG_EDGE_LINE`` 以上）の馬。これも 2 の取り消しに当たれば 注 止まり。
    4. 重い印にしない馬: ``BARRED_POPULARITY`` 番人気以内で見立ての3着以内が ``BARRED_VIEW_RANK`` 位以下の馬（``barred``）。消 にはしないが、
       ○▲△△ にせず 注 止まりにする（期待値が1位なら ◎ にはなる）。
    ``reasons`` は 馬番 → その扱いにした理由。評価できない馬（招待馬で過去走が無い馬）は、どれにもしない。
    線の決め方と過去の成績は、設計書「買うレースと買い目を決める」08 の 2 の「レースの型と買い目」。

    例: 1番人気 3番の危険度が線以上で、1着の予想 20%・市場の見立て 30% なら 消。1着の予想が 32% なら 消 にせず 注（AI では消だったが、…）。
    """

    dangers: tuple[int, ...] = ()
    revived: tuple[int, ...] = ()
    barred: tuple[int, ...] = ()
    reasons: dict[int, str] = field(default_factory=dict)

    @classmethod
    def of(cls, forecast: dict[str, Any]) -> DangerFirst:
        horses = {int(horse[HORSE_NO]): horse for horse in forecast.get("horses") or []
                  if horse.get(HORSE_NO) is not None and not horse.get(UNRATED)}
        cancel = DangerCancelLogic()
        dangers: list[int] = []
        revived: list[int] = []
        reasons: dict[int, str] = {}
        for number, why in {**_logic_doubts(forecast, horses), **_model_doubts(horses)}.items():
            if cancel.overrules(horses[number]):
                revived.append(number)
                reasons[number] = f"{why[0]}だったが、{_win_words(horses[number])}なので、ひもに残す"
            else:
                dangers.append(number)
                reasons[number] = why[1]
        barred = _barred(forecast, horses, (*dangers, *revived))
        reasons.update(barred)
        return cls(tuple(sorted(dangers)), tuple(sorted(revived)), tuple(sorted(barred)), reasons)

    @property
    def held(self) -> tuple[int, ...]:
        """注 止まりの馬（取り消した馬と、重い印にしない馬）。"""
        return (*self.revived, *self.barred)


def _model_doubts(horses: dict[int, dict[str, Any]]) -> dict[int, tuple[str, str]]:
    """危険な人気馬の予想が消した馬 →（取り消すときの書き出し, 消 の理由）。危険度か線の無い馬（人気馬でない・線の無い人気帯）は入らない。"""
    found = {}
    for number, horse in horses.items():
        score, line = horse.get(DANGER_SCORE), horse.get(DANGER_LINE)
        if not _is_number(score) or not _is_number(line) or float(score) < float(line):
            continue
        reason = (f"危険な人気馬（{_popularity(horse)}番人気）。人気馬の予想で4着以下になる確率が {float(horse.get(OUT_PROBABILITY) or 0.0):.1%} と、"
                  f"市場の見立て {float(horse.get(MARKET_OUT) or 0.0):.1%} より {float(score) * 100:.1f}ポイント高く、"
                  f"人気帯の線（{float(line) * 100:.1f}ポイント）以上")
        found[number] = ("AI（危険な人気馬の予想）では消", reason)
    return found


def _logic_doubts(forecast: dict[str, Any], horses: dict[int, dict[str, Any]]) -> dict[int, tuple[str, str]]:
    """独自ロジックが 消 の候補にした馬 →（取り消すときの書き出し, 消 の理由）。複勝オッズの無い予想は空。"""
    edges = place_edges(priced_horses(forecast))
    rank = own_top3_rank(forecast)
    found = {}
    for number, horse in horses.items():
        edge = edges.get(number)
        if edge is None or _popularity(horse) > LOGIC_POPULARITY or edge > EDGE_LINE:
            continue
        low_view = rank.get(number, 0) >= LOGIC_VIEW_RANK
        if not low_view and edge > STRONG_EDGE_LINE:
            continue
        gap = f"予想の3着以内の確率が複勝オッズから見た率より {-edge * 100:.0f}ポイント低い"
        view = f"・見立てでも3着以内が {rank[number]}位" if low_view else ""
        found[number] = (f"独自ロジックでは消の候補（{gap}{view}）", f"{_popularity(horse)}番人気だが、{gap}{view}")
    return found


def _barred(forecast: dict[str, Any], horses: dict[int, dict[str, Any]], decided: tuple[int, ...]) -> dict[int, str]:
    """重い印にしない馬 → 理由（消 と 取り消した馬は入らない）。見立ての無い予想は空。"""
    rank = own_top3_rank(forecast)
    return {number: f"{_popularity(horse)}番人気だが、見立てでは3着以内が {rank[number]}位なので、相手の重い印にしない（ひもに残す）"
            for number, horse in horses.items()
            if number not in decided and _popularity(horse) <= BARRED_POPULARITY and rank.get(number, 0) >= BARRED_VIEW_RANK}


def _win_words(horse: dict[str, Any]) -> str:
    """取り消しの根拠の言い方（例 ``1着の予想（32.0%）が市場の見立て（30.0%）以上``）。"""
    return f"1着の予想（{float(horse[WIN_PROBABILITY]):.1%}）が市場の見立て（{float(horse[MARKET_WIN]):.1%}）以上"


def _popularity(horse: dict[str, Any]) -> int:
    """単勝人気（無い馬は、人気馬の決まりに当たらないよう大きな数）。"""
    place = horse.get(POPULARITY)
    return int(place) if _is_number(place) else 999


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == value
