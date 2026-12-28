"""南関東の改善の案: 並行記録が、決めた方式と同じ入力から、別の方式の名前で記録する（docs/改善研究の決まり.md・parallel/live_candidates.py）。

決めた方式（strategy.py・chosen.py）は変えずに、買うレースと買う組の選び方だけを替える。賭け金はどれも1点 100 円。
- 単勝と枠連がそろったレースだけ: 単勝（期待値 1.10 以上の馬）と枠連（期待値 1.20 以上の組）の両方が出たレースだけを、決めた方式と同じ組で買う。購入率を下げた形。
  枠連だけが線を超えたレースは、枠連の払戻の見込みが高すぎるせいで超えただけのことが多いので、買わない。
- 単勝の馬の枠から枠連: 単勝で線を超えた馬がいるレースだけ、その馬の単勝と、その馬の枠を含む枠連（期待値 1.20 以上を5点まで）を買う。点数も下げた形。
- 枠連の見積もり直し: 枠連の当たる確率と払戻の見込みを、もう見た期間の当たり外れで直してから選ぶ（frame_fix.py。係数は保存したものを読む）。枠連の線は単勝と同じ 1.10 にする。レースは絞らない。
推奨度は付けない（決めた方式の推奨度の元のレースの点は、買うレースを選ぶ力が無かったため）。買い目は、研究で成績を数えた形（forms.py）と同じになる（e24_same_bets.py が確かめる）。
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from dataclasses import replace
from functools import partial

import pandas as pd
import setup  # noqa: F401  置き場の準備（共通部品を読み込めるようにする）

import backtest
import chosen
import decision
import frame_fix
import strategy

RULE = replace(chosen.RULE, grades={"－": 0.0})
FIXED_LINE = chosen.RULE.single_ev          # 見積もりを直した枠連の線
NO_ODDS = "発走前のオッズの記録が無い"
Judge = Callable[[str, pd.DataFrame, pd.DataFrame, Collection[str]], decision.Decision]
Made = tuple[list[decision.Decision], dict[str, str]]


def highest(options: pd.DataFrame) -> str:
    """見送りの理由に書く、いちばん高い期待値と線。"""
    able = options[options["p"] >= RULE.p_min]
    return f"いちばん高い組: {strategy.best_of(able, '枠連')}・{strategy.best_of(able, '単勝')}。線は枠連 {RULE.frame_ev:.2f}・単勝 {RULE.single_ev:.2f}"


def judge_both(race: str, horses: pd.DataFrame, options: pd.DataFrame, sold: Collection[str]) -> decision.Decision:
    if {"単勝", "枠連"} <= set(strategy.options_for(options, sold, RULE)["ticket"]):
        return strategy.decide(race, horses, options, sold, RULE)
    return strategy.skip(race, horses, options, f"単勝と枠連の両方がそろわない（{highest(options)}）")


def judge_axis(race: str, horses: pd.DataFrame, options: pd.DataFrame, sold: Collection[str]) -> decision.Decision:
    singles, frames = options[options["ticket"] == "単勝"], options[options["ticket"] == "枠連"]
    axis = strategy.options_for(singles, sold, RULE)["a"].tolist()
    if not axis:
        return strategy.skip(race, horses, options, f"単勝で線を超えた馬がいない（{highest(options)}）")
    frame = horses.set_index("horse_no").loc[int(axis[0]), "frame"]
    return strategy.decide(race, horses, pd.concat([singles, frames[(frames["a"] == frame) | (frames["b"] == frame)]]), sold, RULE)


def judge_fixed(fix: frame_fix.Fix, race: str, horses: pd.DataFrame, options: pd.DataFrame, sold: Collection[str]) -> decision.Decision:
    """当たる確率の足切り（1%）は、直す前の値で行う（形を比べたときと同じ）。"""
    able = options[options["p"] >= RULE.p_min]
    frames, singles = able[able["ticket"] == "枠連"], able[able["ticket"] == "単勝"]
    ready = frame_fix.apply(frames.assign(pay=frames["ev"] / frames["p"]), fix)[backtest.OPTION]
    return strategy.decide(race, horses, pd.concat([singles, ready]), sold, replace(RULE, frame_ev=FIXED_LINE, p_min=0.0))


def every_race(judge: Judge, given: backtest.Inputs, races: pd.DataFrame) -> Made:
    """全レースの（判断, 作れなかったレース → 理由）。オッズが古いレースは、決めた方式と同じく見送る。検査に通らない判断が1つでもあれば止める。"""
    made, missing = [], {}
    for race in races["race_id"]:
        horses, options, sold = given.horses.get(race), given.options.get(race, backtest.EMPTY), given.sold.get(race, frozenset())
        if horses is None:
            missing[race] = NO_ODDS
            continue
        found = strategy.decide(race, horses, options, sold, RULE, stale=True) if race in given.stale else judge(race, horses, options, sold)
        wrong = decision.problems(found, dict(zip(horses["horse_no"], horses["frame"])), sold)
        if wrong:
            raise ValueError(f"{race}: {wrong}")
        made.append(found)
    return made, missing


def only_both(minutes: int, given: backtest.Inputs, races: pd.DataFrame) -> Made:
    return every_race(judge_both, given, races)


def around_axis(minutes: int, given: backtest.Inputs, races: pd.DataFrame) -> Made:
    return every_race(judge_axis, given, races)


def fixed_frames(minutes: int, given: backtest.Inputs, races: pd.DataFrame) -> Made:
    return every_race(partial(judge_fixed, frame_fix.read(minutes)), given, races)


CANDIDATES = {"単勝と枠連がそろったレースだけ": only_both, "単勝の馬の枠から枠連": around_axis, "枠連の見積もり直し": fixed_frames}
