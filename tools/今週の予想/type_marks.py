"""レースの型ごとの印: 先に決めた 消 を除いて、◎ は期待値1位の馬、○▲△△ は見立て（オッズを見ない予想）の順、☆ は大穴、注 はひも。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from 今週の予想.big_upset_pick import BIG_UPSET
from 今週の予想.corrected_win import by_probability, corrected_values
from 今週の予想.danger_first import DangerFirst
from 今週の予想.forecast_columns import HORSE_NO, POPULARITY, TRIO_UPSET, UNRATED, WIN_ODDS
from 今週の予想.huge_upset_pick import HUGE_UPSET, THIRD_WORDS, is_third
from 今週の予想.longshot_odds import LONGSHOT_ODDS_WORDS, is_longshot, win_odds
from 今週の予想.mark_rule import TOP_ODDS_LIMIT
from 今週の予想.own_view import own_win_order, own_win_rank
from 今週の予想.race_marks import RaceMarks
from 今週の予想.race_type import HIT, RaceType
from 今週の予想.type_bets import STAR_VALUE_LINE, TOP_VALUE_LINE
from 今週の予想.type_skip import TypeSkip
from 今週の予想.unrated_numbers import unrated_numbers

#: 相手の頭数（○▲△△）と、注 の頭数（ひも。疑った馬を先に入れ、残りの枠を見立ての順で埋める）。
MATES = 4
NOTES = 2
#: ◎ にした理由。
HIT_REASON = "人気上位の強い馬の中で、勝つ確率がいちばん高い"
VIEW_REASON = "見立て（オッズを見ない予想）の1位"
NO_VIEW_REASON = "勝つ確率がいちばん高い（見立ての無い予想）"


class TypeMarks:
    """印は、先に決めた 消（``DangerFirst``）と、評価できない馬（``unrated_numbers``）を除いた馬に、上から順に付ける。
    消 の馬と評価できない馬は、どの印にも買い目にも入れない（評価できない馬は 消 の印も付かず、無印）。

    - ◎: 的中狙いは、人気上位の強い馬（``RaceType.strong``）の中で勝つ確率（直した1着の確率）の1位。期待値狙い・高配当狙いは、買うかどうかに
      関係なく、期待値1位の馬（単勝 30倍以下。消 と、AI かロジックが疑って取り消した馬を除く）。その馬の期待値が ``TOP_VALUE_LINE`` 以上なら
      ◎ の買い目を買う（``buys_top``）。期待値を出せなければ、見立ての1着の確率の1位。
    - ○▲△△: 見立ての1着の確率の順（◎・☆・消・注 止まりの馬を除く）。的中狙いの ○ だけは、人気上位の強い馬のもう1頭。
    - ☆: 期待値狙い・高配当狙いのレースで、大穴（単勝 ``longshot_odds.LONGSHOT_ODDS`` 倍以上）で期待値（直した1着の確率 × 単勝オッズ）が
      ``STAR_VALUE_LINE`` 以上の馬のうち、期待値がいちばん高い馬（消 と取り消した馬を除く）。大穴は人気の順位でなく単勝オッズで決める。
      ◎ の買い目を買うレースでは ◎ も除く（◎ とは別の大穴）。買わないレースでは、その馬が ◎ 自身のこともあり、
      そのときは印は ◎ のままで、☆ の買い方（単勝・複勝と3連複）を ◎ でする（``star`` が ``top`` と同じ）。
    - 注: ひも。先に、AI かロジックが疑ったが消さなかった馬（``DangerFirst.held``。取り消した馬と、人気はあるが見立ての低い馬）を全部入れ、
      ``NOTES`` 頭に足りなければ、見立ての順で ○▲△△ の次の馬で埋める。疑った馬は ○▲△△ にも ☆ にもしない（人気はあるが見立ての低い馬だけは、
      期待値が1位なら ◎ になる）。
    - 消: ``DangerFirst.dangers``。
    見立ての無い予想（見立てのモデルが入る前の版）は、見立ての代わりに勝つ確率の順を使う。型を判定できないレース（木曜・前日の予想）は、
    見立ての順の印（``_view_only``）。線の決め方と過去の成績は、設計書「買うレースと買い目を決める」08 の 2 の「レースの型と買い目」。

    例: 期待値狙いで期待値1位が 5番・期待値 1.31、見立ての順が 3・8・5・11・2・7・9 なら ◎5 ○3 ▲8 △11 △2 注7 注9。
    """

    def of(self, forecast: dict[str, Any], race_type: RaceType, danger: DangerFirst | None = None,
           styles: Mapping[int, str] | None = None) -> RaceMarks:
        """``styles`` は 馬番 → 推定脚質（予想の JSON に推定脚質が残っていない予想で、見送りの理由を印の理由に書くときだけ使う）。"""
        danger = danger if danger is not None else DangerFirst.of(forecast)
        unrated = unrated_numbers(forecast)
        left_out = (*danger.dangers, *sorted(unrated))
        own = [number for number in own_win_order(forecast) if number not in left_out]
        if not race_type.judged:
            return self._view_only(forecast, own, danger)
        ranked = by_probability(forecast, left_out)
        view = own or ranked
        values = corrected_values(forecast)
        popularity = popularities(forecast)
        odds = win_odds(forecast)
        fixed: list[int] = []
        buys = False
        skip = TypeSkip()
        if race_type.kind == HIT:
            heads = sorted((number for number in race_type.strong if number not in unrated),
                           key=lambda number: ranked.index(number) if number in ranked else len(ranked))
            if not heads:
                return self._view_only(forecast, view, danger)
            top, fixed = heads[0], heads[1:]
            reasons = {top: HIT_REASON}
        else:
            top = _value_top(forecast, values, danger)
            if top is None:
                return self._view_only(forecast, view, danger)
            buys = values[top] >= TOP_VALUE_LINE
            skip = TypeSkip.of(forecast, top, styles)
            shown = _top_words(buys, skip)
            reasons = {top: f"単勝 {TOP_ODDS_LIMIT:.0f}倍以下の馬の中で期待値がいちばん高い（{values[top]:.2f}。{shown}）"}
        star = None if race_type.kind == HIT else star_of(values, odds, (*left_out, *danger.revived, *((top,) if buys else ())))
        if star is not None and star != top:
            reasons[star] = (f"{odds_words(star, odds, popularity)}で期待値 {values[star]:.2f}"
                             f"（{LONGSHOT_ODDS_WORDS}で期待値 {STAR_VALUE_LINE:.2f} 以上の馬の中でいちばん高い）")
        elif star is not None:
            reasons[top] += (f"。{odds_words(top, odds, popularity)}の大穴だが、単勝・複勝と3連複は見送り" if skip.star_reason
                             else f"。{odds_words(top, odds, popularity)}の大穴なので、単勝・複勝と3連複を買う")
        mates, notes = _mates_and_notes(view, top, star, fixed, danger)
        reasons.update(_note_reasons(forecast, notes, danger, buys=buys and not skip.top_reason, level=forecast.get(TRIO_UPSET)))
        reasons.update({number: danger.reasons[number] for number in danger.dangers})
        return RaceMarks(top, tuple(mates), star, danger.dangers, buys, reasons, tuple(notes))

    @staticmethod
    def _view_only(forecast: dict[str, Any], view: list[int], danger: DangerFirst) -> RaceMarks:
        """型を判定できない予想（木曜・前日の予想など）の印: 見立てがあれば、消 を除いた見立ての順の ◎○▲△△・注 と 消
        （☆ は当日のオッズで決めるので付けない）。見立ても無ければ空（前からの印をそのまま使う）。"""
        tops = [number for number in view if number not in danger.revived]
        if not tops:
            return RaceMarks()
        top = tops[0]
        mates, notes = _mates_and_notes(view, top, None, [], danger)
        reasons = {top: VIEW_REASON if own_win_order(forecast) else NO_VIEW_REASON}
        reasons.update(_note_reasons(forecast, notes, danger))
        reasons.update({number: danger.reasons[number] for number in danger.dangers})
        return RaceMarks(top, tuple(mates), None, danger.dangers, False, reasons, tuple(notes))


def _top_words(buys: bool, skip: TypeSkip) -> str:
    """◎ の理由の後ろに添える、◎ の買い目を買うかどうかの言い方。線を超えても、見送りのロジックに当たれば買わない。"""
    if not buys:
        return f"{TOP_VALUE_LINE:.2f} 以上で ◎ の買い目を買う"
    return f"{TOP_VALUE_LINE:.2f} 以上だが、◎ の買い目は見送り" if skip.top_reason else "◎ の買い目を買う"


def _value_top(forecast: dict[str, Any], values: dict[int, float], danger: DangerFirst) -> int | None:
    """期待値1位の馬（消・取り消した馬・評価できない馬を除く。単勝 ``TOP_ODDS_LIMIT`` 倍以下の馬がいればその中から）。同じ期待値なら馬番の小さい馬。
    期待値のある馬がいなければ None。"""
    horses = {int(horse[HORSE_NO]): horse for horse in forecast.get("horses") or [] if horse.get(HORSE_NO) is not None}
    skipped = {*danger.dangers, *danger.revived}
    found = [number for number in values if number not in skipped and number in horses and not horses[number].get(UNRATED)]
    capped = [number for number in found if float(horses[number][WIN_ODDS]) <= TOP_ODDS_LIMIT]
    return min(capped or found, key=lambda number: (-values[number], number), default=None)


def star_of(values: dict[int, float], odds: dict[int, float], excluded: tuple[int, ...]) -> int | None:
    """☆ の馬: 大穴（単勝オッズ ``odds`` が ``longshot_odds.LONGSHOT_ODDS`` 倍以上）で期待値 ``values`` が ``STAR_VALUE_LINE`` 以上の馬のうち、期待値が
    いちばん高い馬（``excluded`` の馬を除く。いなければ None）。同じ期待値なら馬番の小さい馬。"""
    found = [number for number, price in odds.items()
             if is_longshot(price) and number not in excluded and values.get(number, 0.0) >= STAR_VALUE_LINE]
    return min(found, key=lambda number: (-values[number], number)) if found else None


def odds_words(number: int, odds: dict[int, float], popularity: dict[int, int]) -> str:
    """大穴の理由に添える、単勝オッズと人気（例 ``単勝 25.3倍（9番人気）``。人気が無ければ倍率だけ）。"""
    words = f"単勝 {odds[number]:.1f}倍"
    return f"{words}（{popularity[number]}番人気）" if number in popularity else words


def _mates_and_notes(view: list[int], top: int, star: int | None, fixed: list[int], danger: DangerFirst) -> tuple[list[int], list[int]]:
    """○▲△△ の馬と、注 の馬。``view`` は 消 を除いた見立ての順、``fixed`` は先に ○ から入れる馬（的中狙いの人気上位のもう1頭）。"""
    used = {top, star, *danger.held, *fixed}
    order = [number for number in view if number not in used]
    mates = [*fixed, *order][:MATES]
    spare = [number for number in order if number not in mates]
    doubted = [number for number in danger.held if number not in (top, star)]
    return mates, [*doubted, *spare[:max(0, NOTES - len(doubted))]]


def _note_reasons(forecast: dict[str, Any], notes: list[int], danger: DangerFirst, *, buys: bool = False, level: str | None = None) -> dict[int, str]:
    """注 の理由。疑った馬は、疑った理由（``DangerFirst.reasons``）。ほかは、見立ての順位と、買い目のどこに入るか。"""
    rank = own_win_rank(forecast)
    odds = win_odds(forecast)
    plain = {}
    for number in notes:
        uses = [use for use in ("◎ の3連単の3着に入れる" if buys else "", _upset_use(level, odds.get(number))) if use]
        use = "。".join(uses) or "このレースの買い目には入れない"
        plain[number] = f"ひもの候補（見立て {rank[number]}位。{use}）" if number in rank else f"ひもの候補（{use}）"
    return {**plain, **{number: danger.reasons[number] for number in notes if number in danger.reasons}}


def _upset_use(level: str | None, odds: float | None) -> str:
    """注 の馬（単勝オッズ ``odds``）が、大荒れ・超荒れの買い目のどこに入るか。入らなければ空。
    大荒れの買い目は大穴の入る組だけ、超荒れの買い目の3頭目は単勝 20〜100倍の大穴だけ。"""
    if level == BIG_UPSET:
        return f"3連複が{BIG_UPSET}の見込みなので、割安で大穴（{LONGSHOT_ODDS_WORDS}の馬）の入る組なら、{BIG_UPSET}の買い目の相手に入れる"
    if level == HUGE_UPSET and is_third(odds):
        return f"3連複が{HUGE_UPSET}の見込みで、{THIRD_WORDS}なので、穴の馬がいれば、{HUGE_UPSET}の買い目の3連複の3頭目に入る"
    return ""


def popularities(forecast: dict[str, Any]) -> dict[int, int]:
    """馬番 → 単勝人気（人気の無い馬は入らない）。"""
    found = {}
    for horse in forecast.get("horses") or []:
        place = horse.get(POPULARITY)
        if horse.get(HORSE_NO) is not None and isinstance(place, (int, float)) and not isinstance(place, bool):
            found[int(horse[HORSE_NO])] = int(place)
    return found
