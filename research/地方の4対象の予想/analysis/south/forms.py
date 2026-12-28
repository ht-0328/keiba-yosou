"""買い方の形の一覧: 候補の全部（単勝と枠連）から買う組を選ぶ関数。改善の案はこの中から選ぶ（candidates_live.py）。

- どの形も、買う時刻に見えている値（確率・期待値・枠）だけで選ぶ。
- 「単勝で線を超えた馬」= 当たる確率 1% 以上で期待値がいちばん高い馬が、単勝の線（1.10）以上のとき、その馬。
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

import frame_fix
import outcomes

NOW = "今の形"
FIXED_LINE = 1.10          # 見積もりを直した枠連の線（単勝の線と同じにする。成績を見て決めたものではない）


def singles(picks: pd.DataFrame) -> pd.DataFrame:
    return picks[picks["ticket"] == "単勝"]


def with_single(picks: pd.DataFrame) -> pd.DataFrame:
    """単勝で線を超えた馬がいるレースだけ（買う組は変えない）。"""
    return picks[picks["race_id"].isin(set(singles(picks)["race_id"]))]


def both(picks: pd.DataFrame) -> pd.DataFrame:
    """単勝と枠連の両方が出たレースだけ。"""
    kept = with_single(picks)
    return kept[kept["race_id"].isin(set(kept.loc[kept["ticket"] == "枠連", "race_id"]))]


def without_single(picks: pd.DataFrame) -> pd.DataFrame:
    """枠連だけで線を超えたレース（案ではなく、下がった原因を見るための切り口）。"""
    return picks[~picks["race_id"].isin(set(singles(picks)["race_id"]))]


def around_axis(table: pd.DataFrame) -> pd.DataFrame:
    """単勝で線を超えた馬がいるレースだけ。枠連は、その馬の枠を含む組の中から選ぶ。"""
    axis = table["race_id"].map(singles(outcomes.picked(table)).set_index("race_id")["frame_of"])
    return outcomes.picked(table[axis.notna() & ((table["ticket"] == "単勝") | (table["a"] == axis) | (table["b"] == axis))])


def fixed(table: pd.DataFrame, view: bool = True, line: float = FIXED_LINE) -> pd.DataFrame:
    """枠連の見積もりを直して選ぶ（枠連の線は ``line``、単勝は今のまま）。"""
    return outcomes.picked(frame_fix.walk(table, view), frame_ev=line)


FORMS: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {
    NOW: outcomes.picked,
    "単勝で線を超えた馬がいるレースだけ": lambda table: with_single(outcomes.picked(table)),
    "単勝と枠連の両方が出たレースだけ": lambda table: both(outcomes.picked(table)),
    "単勝だけ": lambda table: singles(outcomes.picked(table)),
    "枠連だけ": lambda table: outcomes.picked(table)[lambda t: t["ticket"] == "枠連"],
    "単勝＋その馬の枠を含む枠連": around_axis,
    "枠連の払戻を直す": lambda table: fixed(table, view=False),
    "枠連の払戻と確率を直す": fixed,
    "枠連の払戻を直す＋単勝で線を超えた馬がいるレースだけ": lambda table: with_single(fixed(table, view=False)),
    "枠連の払戻と確率を直す＋単勝で線を超えた馬がいるレースだけ": lambda table: with_single(fixed(table)),
    "枠連の払戻と確率を直す＋単勝と枠連の両方が出たレースだけ": lambda table: both(fixed(table)),
}
