"""通知に出す「見立ての印」。◎ の決め方を、レースの型（race_kind.py）ごとに変える。買い目は決めた方式（対象ごとの strategy.py）のまま、1点も変えない。

- ◎ … レースの型で決める。固い = 能力どおり（勝つ確率1位の馬。1番人気も外さない）、高配当狙い = 人気馬に勝てそうな穴馬、混戦 = 期待値で選んだ馬。
  型を決められないレース（人気かオッズの無い馬がいる）は、勝つ確率1位の馬。
- ○▲△△ … ◎ を除いた、勝つ確率（市場と独自の予想を合わせたもの。馬の表の p_win）の高い順の4頭（同じ確率なら人気の上の馬、次に馬番の小さい馬）。
- ☆ … 決めた方式の ☆ と、決めた方式の ◎（買う馬）や単勝の狙い馬が上の5頭に入らないときのその馬（妙味で買う馬）。
- 注 … 決めた方式の 注 と、買い目に入っているのに印が無くなる馬（買う馬には、必ず印がある）。
- 消 … 決めた方式の 消（買い目から外した人気馬）のうち、上の5頭に入らない馬。上の5頭に入る馬は、上の印になる（通知の「注意する人気馬」の行には、どちらも載る）。

南関東・高知ファイナル・交流重賞は、「期待値で選んだ馬」に、単勝の狙い馬（close_value.py。締め切りの見立ての期待値が線以上で、いちばん高い馬）を先に使う。
いないレースは、決めた方式の買う馬（交流重賞は、買う馬を期待値で選ばないので、型の決まりのまま）。
勝つ確率の無いレース（予想を作れなかったとき）は、決めた方式の印をそのまま返す。
"""

from __future__ import annotations

import pandas as pd

import base
import close_value
import decision
import race_kind

#: ◎（型で決める）と、勝つ確率の順に付ける印。
BY_CHANCE = ("◎", "○", "▲", "△", "△")
TOP, VALUE, NOTE, OUT = "◎", "☆", "注", "消"


def order(horses: pd.DataFrame) -> list[int]:
    """馬番を、勝つ確率の高い順に（同じ確率なら人気の上の馬、次に馬番の小さい馬）。"""
    table = pd.DataFrame({"horse_no": horses["horse_no"].astype(int), "p_win": horses["p_win"].astype(float), "rank": horses["rank"].astype(float)})
    return table.sort_values(["p_win", "rank", "horse_no"], ascending=[False, True, True], na_position="last")["horse_no"].tolist()


def bought(made: decision.Decision, frames: dict[int, int]) -> set[int]:
    """買い目に入っている馬。枠の券種は、買う枠にいる馬のうち、決めた方式が印（消 を除く）を付けた馬。"""
    found: set[int] = set()
    for ticket, *numbers, _ in made.bets:
        used = {number for number in numbers if number}
        if ticket in base.FRAME_TICKETS:
            found |= {number for number, mark in made.marks.items() if mark != OUT and frames.get(number) in used}
        else:
            found |= used
    return found


def own_pick(made: decision.Decision, horses: pd.DataFrame) -> int | None:
    """期待値で選んだ馬。単勝の狙い馬（馬の表に締め切りの見立ての期待値がある対象だけ。買い目の有無によらない）がいればその馬、いなければ、決めた方式が期待値で選んだ買う馬（決めた方式の ◎）。

    決めた方式の買う馬は、見送りのレースと、買う馬を期待値で選ばない対象（race_kind.NOT_BY_VALUE）には無い。
    """
    found = close_value.pick(horses, made.target, made.race_id)
    if found is not None:
        return found
    if made.kind == decision.SKIP or not made.bets or made.target in race_kind.NOT_BY_VALUE:
        return None
    return next((number for number, mark in made.marks.items() if mark == TOP), None)


def kind(made: decision.Decision, horses: pd.DataFrame) -> race_kind.RaceKind | None:
    """レースの型と、型で決めた ◎。人気・オッズ・勝つ確率のどれかが無い馬がいれば None。"""
    return race_kind.of(horses, own_pick(made, horses))


def shown(made: decision.Decision, horses: pd.DataFrame) -> dict[int, str]:
    """通知に出す印（馬番 → 印）。``horses`` は horse_no・frame・rank・odds・p_win の列を持つ、走る馬の表。"""
    if horses["p_win"].isna().any():
        return dict(made.marks)
    found, ranked = kind(made, horses), order(horses)
    if found is not None:
        ranked = [found.top, *(number for number in ranked if number != found.top)]
    marks = dict(zip(ranked, BY_CHANCE))
    frames = dict(zip(horses["horse_no"].astype(int), horses["frame"].astype(int)))
    for number, mark in made.marks.items():
        if number not in marks:
            marks[number] = VALUE if mark == TOP else mark if mark in (VALUE, NOTE, OUT) else None
    aimed = close_value.pick(horses, made.target, made.race_id)
    if aimed is not None and marks.get(aimed) in (None, NOTE, OUT):          # 単勝の狙い馬は、上の5頭にいなければ ☆
        marks[aimed] = VALUE
    for number in sorted(bought(made, frames)):
        if marks.get(number) is None:
            marks[number] = NOTE
    return {number: mark for number, mark in marks.items() if mark is not None}
