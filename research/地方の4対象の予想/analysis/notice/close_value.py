"""締め切りの見立ての期待値と、それで選ぶ「単勝の狙い馬」（南関東）。

締め切りの見立ての期待値 = 予想の勝つ確率 × 買う時刻の単勝オッズ × exp(締め切りまでのオッズの動きの予想)。
買う時刻のオッズは、締め切りまでに動く（売れる馬は下がる）。動いたあとのオッズで見ても割に合う馬だけを残すための値。
- 予想の勝つ確率 … 盤の p_close（south/board.py。先生を、締め切りの見立てのオッズに当てたもの）。
- オッズの動きの予想 … 盤の drift_all（south/moves.py。log(確定 ÷ 買う時刻) の予想）。

単勝の狙い馬 = この値が ``LINE`` 以上の馬のうち、レースの中でいちばん高い馬（予想の勝つ確率が ``CHANCE_MIN`` 以上の馬だけ）。いないレースが多い。
線と選び方の確かめは single/（数字は reports/ の 単勝の探索/）。通知（outlook_marks.py）と、その確かめ（summary/・single/）で、同じこの部品を使う。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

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


def values(chance: pd.Series, odds: pd.Series, drift: pd.Series) -> pd.Series:
    """馬ごとの締め切りの見立ての期待値。予想の勝つ確率が ``CHANCE_MIN`` より低い馬と、材料の欠けた馬は空（NaN）。"""
    found = chance.astype(float) * odds.astype(float) * np.exp(drift.astype(float).clip(-CLIP, CLIP))
    return found.where(chance.astype(float) >= CHANCE_MIN)


def picks(table: pd.DataFrame, line: float = LINE) -> pd.Series:
    """レースごとの単勝の狙い馬（race_id → 馬番）。いないレースは入らない。``table`` は race_id・horse_no・``COLUMN`` の列を持つ馬の表。

    同じ値なら馬番の小さい馬。
    """
    able = table[table[COLUMN] >= line]
    ordered = able.sort_values(["race_id", COLUMN, "horse_no"], ascending=[True, False, True], kind="stable")
    return ordered.drop_duplicates("race_id").set_index("race_id")["horse_no"].astype(int)


def pick(horses: pd.DataFrame) -> int | None:
    """1レースの単勝の狙い馬の馬番。``horses`` に列 ``COLUMN`` が無いか（南関東でない対象）、線を超える馬がいなければ None。"""
    if COLUMN not in horses or horses.empty:
        return None
    found = picks(horses.assign(race_id=""))
    return int(found.iloc[0]) if len(found) else None
