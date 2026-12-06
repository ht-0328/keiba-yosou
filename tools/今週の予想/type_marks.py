"""レースの型ごとの印: ◎ は期待値1位の馬、○▲△△ は見立て（オッズを見ない予想）の順、☆ は荒れるのレースの大穴、消 は見立ての低い人気馬。"""

from __future__ import annotations

from typing import Any

from 今週の予想.big_upset_pick import BIG_UPSET
from 今週の予想.corrected_win import by_probability, corrected_values
from 今週の予想.huge_upset_pick import HUGE_UPSET
from 今週の予想.forecast_columns import HORSE_NO, IS_DANGER, MARK, MARK_REASON, POPULARITY, PUBLIC_RULE, TRIO_UPSET
from 今週の予想.mark_rule import OUT_MARK
from 今週の予想.own_view import own_top3_rank, own_win_order
from 今週の予想.race_marks import RaceMarks
from 今週の予想.race_type import CONFIDENT, UPSET, RaceType
from 今週の予想.type_bets import OPEN_VALUE_LINE, STAR_POPULARITY, STAR_VALUE_LINE

#: 消 の線: この人気以内（1〜3番人気）で、見立ての3着以内の確率のレース内順位がこの順位以下の馬。
DANGER_POPULARITY = 3
DANGER_RANK = 6
#: 相手の頭数（○▲△△）と、注 の頭数（ひもの候補。見立ての順で △△ の次）。
MATES = 4
NOTES = 2
#: ◎ にした理由。
CONFIDENT_REASON = "勝つ確率がいちばん高い"
VIEW_REASON = "見立て（オッズを見ない予想）の1位"
NO_VIEW_REASON = "勝つ確率がいちばん高い（見立ての無い予想）"


class TypeMarks:
    """印は予想（見立て）で付け、◎ は期待値1位の馬（単勝を買うならこの馬）にする（言うことと買うものを食い違わせない。◎ を人気馬の写しにしない）。
    型を判定できないレースは、見立ての印（``_view_only``）。

    - ◎: 自信ありは勝つ確率（直した1着の確率）の1位。混戦・荒れるは、買うかどうかに関係なく、期待値1位の馬（単勝 30倍以下。公開ルールの直した ◎）。
      その馬の期待値が ``OPEN_VALUE_LINE`` 以上なら単勝を買う（``buys_top``）。期待値1位の馬を決められなければ、見立ての1着の確率の1位。
    - ○▲△△: 見立ての1着の確率の順（◎・☆・消 を除く）。自信ありの ○ だけは勝つ確率の2位（買い目の馬単 ◎→○ の相手）。
    - ☆: 荒れるのレースで、``STAR_POPULARITY`` 番人気以下で期待値（直した1着の確率 × 単勝オッズ）が ``STAR_VALUE_LINE`` 以上の馬のうち、
      期待値がいちばん高い馬（消 を除く）。◎ の単勝を買うレースでは ◎ も除く（◎ とは別の大穴）。◎ の単勝を買わないレースでは、その馬が ◎ 自身の
      こともあり、そのときは印は ◎ のままで、☆ の買い方（単勝と3連複）を ◎ でする（``star`` が ``top`` と同じ）。いなければ付けない。
    - 注: 見立ての順で、○▲△△ の次の ``NOTES`` 頭（◎・☆・消 を除く）。3着までに来るかもしれないひもの候補として出す。型の買い目には入れない
      （ひもとして3連複に入れる形は、過去のどの期間でも回収率が 100% を割った）。3連複が大荒れの見込みのレースだけは、大荒れの買い目
      （``BigUpsetPick``）の相手に入る（割安な組だけ）。超荒れの見込みのレースは、超荒れの買い目（``HugeUpsetPick``）の3連複の3頭目
      （消を除いた全頭）に入る。見立ての無い予想には付けない。
    - 消: 危険な人気馬の予想（予想「人気馬が4着以下になるかを予想」。予想の JSON の印が 消 で ``is_danger`` が真の馬。1レース1頭まで）と、
      ``DANGER_POPULARITY`` 番人気以内で見立ての3着以内の確率が ``DANGER_RANK`` 位以下の馬。◎ と自信ありの ○ は買い目の馬なので 消 にせず、
      注意の1行（``caution``）にする。
    見立ての無い予想（見立てのモデルが入る前の版）は、見立ての代わりに勝つ確率の順を使い、消 は付けない。
    線の決め方と過去の成績は、設計書「買うレースと買い目を決める」08 の 2 の「レースの型と買い目」。

    例: 混戦で期待値1位が 5番・期待値 1.31、見立ての順が 3・8・5・11・2・7 なら ◎5 ○3 ▲8 △11 △2（期待値が 1.10 でも ◎ は 5 で、単勝は買わない）。
    """

    def of(self, forecast: dict[str, Any], race_type: RaceType) -> RaceMarks:
        own = own_win_order(forecast)
        if not race_type.judged:
            return self._view_only(forecast, own)
        ranked = by_probability(forecast)
        view = own or ranked
        judged = forecast.get(PUBLIC_RULE) or {}
        value = float(judged["value"]) if judged.get("ready") else None
        if race_type.kind == CONFIDENT:
            top, held, buys = ranked[0], (ranked[0], ranked[1]), False
            reasons = {top: CONFIDENT_REASON}
        elif value is not None:
            top = int(judged["top"])
            held, buys = (top,), value >= OPEN_VALUE_LINE
            shown = "単勝を買う馬" if buys else f"{OPEN_VALUE_LINE:.2f} 以上で単勝を買う"
            reasons = {top: f"単勝 30倍以下の馬の中で期待値がいちばん高い（{value:.2f}。{shown}）"}
        else:
            top, held, buys = view[0], (view[0],), False
            reasons = {top: VIEW_REASON if own else NO_VIEW_REASON}
        popularity, rank = _popularity(forecast), own_top3_rank(forecast)
        flagged = _danger_model(forecast)
        candidates = [*flagged, *(number for number in _danger_candidates(popularity, rank) if number not in flagged)]
        dangers = [number for number in candidates if number not in held]
        star = _star(forecast, popularity, (*((top,) if buys else ()), *dangers)) if race_type.kind == UPSET else None
        skipped = {top, star, *dangers}
        mates = [ranked[1]] if race_type.kind == CONFIDENT else []
        mates += [number for number in view if number not in skipped and number not in mates]
        reasons.update({number: flagged.get(number) or f"{popularity[number]}番人気だが、見立てでは3着以内が {rank[number]}位" for number in dangers})
        if star is not None and star != top:
            reasons[star] = (f"{popularity[star]}番人気で期待値 {corrected_values(forecast)[star]:.2f}"
                             f"（{STAR_POPULARITY}番人気以下で期待値 {STAR_VALUE_LINE:.2f} 以上の馬の中でいちばん高い）")
        elif star is not None:
            reasons[top] += f"。{popularity[top]}番人気の大穴なので、単勝と3連複を買う"

        held_dangers = [number for number in candidates if number in held]
        caution = _caution(held_dangers[0], top, popularity, rank, number_flagged=held_dangers[0] in flagged) if held_dangers else ""
        notes = mates[MATES:MATES + NOTES] if own else []
        reasons.update(_note_reasons(forecast, notes, level=forecast.get(TRIO_UPSET)))
        return RaceMarks(top, tuple(mates[:MATES]), star, tuple(dangers), buys, reasons, caution, tuple(notes))

    @staticmethod
    def _view_only(forecast: dict[str, Any], view: list[int]) -> RaceMarks:
        """型を判定できない予想（木曜・前日の予想など）の印: 見立てがあれば、見立ての順の ◎○▲△△ と 消（☆ は当日のオッズで決めるので付けない）。
        見立ても無ければ空（前からの印をそのまま使う）。"""
        if not view:
            return RaceMarks()
        popularity, rank = _popularity(forecast), own_top3_rank(forecast)
        flagged = _danger_model(forecast)
        candidates = [*flagged, *(number for number in _danger_candidates(popularity, rank) if number not in flagged)]
        dangers = [number for number in candidates if number != view[0]]
        reasons = {view[0]: VIEW_REASON,
                   **{number: flagged.get(number) or f"{popularity[number]}番人気だが、見立てでは3着以内が {rank[number]}位" for number in dangers}}
        mates = [number for number in view[1:] if number not in dangers]
        notes = mates[MATES:MATES + NOTES]
        reasons.update(_note_reasons(forecast, notes))
        return RaceMarks(view[0], tuple(mates[:MATES]), None, tuple(dangers), False, reasons, "", tuple(notes))


def _note_reasons(forecast: dict[str, Any], notes: list[int], *, level: str | None = None) -> dict[int, str]:
    """注 の理由（見立ての順位と、買い目に入れるか）。``level`` は当日のレースの3連複の荒れ具合。大荒れなら大荒れの買い目の相手に、
    超荒れなら超荒れの買い目の3連複の3頭目（消を除いた全頭）に入る。ほかは買い目に入れない。"""
    rank = {number: place + 1 for place, number in enumerate(own_win_order(forecast))}
    use = {BIG_UPSET: f"3連複が{BIG_UPSET}の見込みなので、割安な組なら買い目の相手に入れる",
           HUGE_UPSET: f"3連複が{HUGE_UPSET}の見込みなので、穴の馬がいれば、超荒れの買い目の3連複（3頭目は消を除いた全頭）に入る"}.get(level or "", "買い目には入れない")
    return {number: f"ひもの候補（見立て {rank[number]}位。{use}）" for number in notes}


def _popularity(forecast: dict[str, Any]) -> dict[int, int]:
    """馬番 → 単勝人気（人気の無い馬は入らない）。"""
    found = {}
    for horse in forecast.get("horses") or []:
        place = horse.get(POPULARITY)
        if horse.get(HORSE_NO) is not None and isinstance(place, (int, float)) and not isinstance(place, bool):
            found[int(horse[HORSE_NO])] = int(place)
    return found


def _danger_model(forecast: dict[str, Any]) -> dict[int, str]:
    """危険な人気馬の予想が 消 にした馬 → その理由（予想の JSON の印が 消 で ``is_danger`` が真の馬。1レース1頭まで）。"""
    return {int(horse[HORSE_NO]): str(horse.get(MARK_REASON) or "危険な人気馬") for horse in forecast.get("horses") or []
            if horse.get(HORSE_NO) is not None and horse.get(MARK) == OUT_MARK and bool(horse.get(IS_DANGER))}


def _danger_candidates(popularity: dict[int, int], rank: dict[int, int]) -> list[int]:
    """消 の決まりに当たる馬（人気の順）。見立ての無い予想は空。"""
    found = [number for number, place in popularity.items() if place <= DANGER_POPULARITY and rank.get(number, 0) >= DANGER_RANK]
    return sorted(found, key=lambda number: popularity[number])


def _star(forecast: dict[str, Any], popularity: dict[int, int], excluded: tuple[int, ...]) -> int | None:
    """☆ の馬（いなければ None）。同じ期待値なら馬番の小さい馬。"""
    values = corrected_values(forecast)
    found = [number for number, place in popularity.items()
             if place >= STAR_POPULARITY and number not in excluded and values.get(number, 0.0) >= STAR_VALUE_LINE]
    return min(found, key=lambda number: (-values[number], number)) if found else None


def _caution(number: int, top: int, popularity: dict[int, int], rank: dict[int, int], *, number_flagged: bool = False) -> str:
    """消 の決まりに当たるのに、買い目の馬なので ◎ か ○ にした馬の1行。"""
    mark = "◎" if number == top else "○"
    if number_flagged:
        return f"注意: {mark} {number} は、人気馬の予想では危険な人気馬（買い目の馬なので {mark} にした）"
    return f"注意: {mark} {number} は {popularity[number]}番人気だが、見立てでは3着以内が {rank[number]}位（買い目の馬なので {mark} にした）"
