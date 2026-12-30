"""締め切りの見立ての期待値と、それで選ぶ「単勝の狙い馬」（南関東・高知ファイナル・交流重賞）。

締め切りの見立ての期待値 = 予想の勝つ確率 × 買う時刻の単勝オッズ × exp(締め切りまでのオッズの動きの予想)。
買う時刻のオッズは、締め切りまでに動く（売れる馬は下がる）。動いたあとのオッズで見ても割に合う馬だけを残すための値。
- 南関東 … 予想の勝つ確率は盤の p_close（south/board.py。先生を、締め切りの見立てのオッズに当てたもの）、オッズの動きの予想は盤の drift_all（south/moves.py）。
- 高知ファイナル … 予想の勝つ確率は全場で学んだ先生、オッズの動きの予想は高知ファイナルのレースだけで学んだもの（live/aimed_value.py。確かめは single/）。
- 交流重賞 … 予想の勝つ確率は全場で学んだ先生と南関東で学んだ先生の平均、オッズの動きの予想は交流重賞のレースだけで学んだもの（同じ live/aimed_value.py）。

単勝の狙い馬 = 対象ごとの決まり（``RULES``）を満たす馬のうち、この値がレースの中でいちばん高い馬。いないレースが多い。
- 南関東 … 値が ``LINE`` 以上（予想の勝つ確率が ``CHANCE_MIN`` 以上の馬だけ）。
- 高知ファイナル … 値が 1.0 以上・予想の勝つ確率が 3% 以上・オッズが下がらない見込み（動きの予想が 0 以上）の馬だけ。
- 交流重賞 … 値が 1.0 以上・予想の勝つ確率が 10% 以上の馬だけ。
線と選び方の確かめは single/（数字は reports/ の 単勝の探索/）。通知（outlook_marks.py）と、その確かめ（summary/・single/）で、同じこの部品を使う。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import base
from aim_rule import AimRule

#: 馬の表の列の名前。
COLUMN = "ev_close"
#: 単勝の狙い馬にする線（締め切りの見立ての期待値がこれ以上）。
LINE = 1.3
#: 予想の勝つ確率がこれより低い馬は選ばない。
CHANCE_MIN = 0.01
#: オッズの動きの予想（対数）を、この幅に収めてから使う（外れた予想で値が跳ねないように）。
CLIP = 1.5
#: 通知に出す言い方。
NAME = "締め切りの見立ての期待値で選んだ馬"
MEANS = "締め切りまでにオッズが動いたあとでも割に合う見込みの馬。"
#: 対象ごとの決まり。無い対象には、単勝の狙い馬が無い。
RULES = {
    base.SOUTH: AimRule(LINE, CHANCE_MIN, f"{MEANS}締め切りの見立ての期待値が {LINE:g} 以上で、レースの中でいちばん高い"),
    base.KOCHI_FINAL: AimRule(1.0, 0.03, f"{MEANS}締め切りの見立ての期待値が 1 以上・予想の勝つ見込みが 3% 以上・オッズが下がらない見込みの馬のうち、いちばん高い", stay=0.0, teacher="all"),
    base.GRADED: AimRule(1.0, 0.10, f"{MEANS}締め切りの見立ての期待値が 1 以上・予想の勝つ見込みが 10% 以上の馬のうち、いちばん高い"),
}


def values(chance: pd.Series, odds: pd.Series, drift: pd.Series, rule: AimRule = RULES[base.SOUTH]) -> pd.Series:
    """馬ごとの締め切りの見立ての期待値。決まりの確率・動きの条件を満たさない馬と、材料の欠けた馬は空（NaN）。線は見ない（``picks`` が見る）。"""
    found = chance.astype(float) * odds.astype(float) * np.exp(drift.astype(float).clip(-CLIP, CLIP))
    able = chance.astype(float) >= rule.chance_min
    if rule.stay is not None:
        able &= drift.astype(float) >= rule.stay
    return found.where(able)


def picks(table: pd.DataFrame, line: float = LINE) -> pd.Series:
    """レースごとの単勝の狙い馬（race_id → 馬番）。いないレースは入らない。``table`` は race_id・horse_no・``COLUMN`` の列を持つ馬の表。

    同じ値なら馬番の小さい馬。
    """
    able = table[table[COLUMN] >= line]
    ordered = able.sort_values(["race_id", COLUMN, "horse_no"], ascending=[True, False, True], kind="stable")
    return ordered.drop_duplicates("race_id").set_index("race_id")["horse_no"].astype(int)


def pick(horses: pd.DataFrame, target: str) -> int | None:
    """1レースの単勝の狙い馬の馬番。決まりの無い対象か、``horses`` に列 ``COLUMN`` が無いか（値を作れなかったとき）、線を超える馬がいなければ None。"""
    if target not in RULES or COLUMN not in horses or horses.empty:
        return None
    found = picks(horses.assign(race_id=""), RULES[target].line)
    return int(found.iloc[0]) if len(found) else None
