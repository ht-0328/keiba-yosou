"""通常の予想に段ごとの点数を足したときの、単勝の見立て（◎ と期待値の馬）を、予想そのままと並べて作る。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from 帯狙い.virtual_rules import REGULAR_WEIGHTS, WIN_VALUE_LINE

#: 見立ての名前（予想そのまま・予想に点数を足したもの）。
PLAIN, PLUS = "予想", "予想＋点数"
#: 全部の馬の確率の並びの名前（封をした期間の最終の確かめ H42 が、勝ち馬に置いた確率を比べるのに使う）。
ALL_HORSES = "全部の馬"
_NEEDED = ["horse_no", "win_probability", "win_odds"]


class VirtualWinPicks:
    """``picks`` は、見立ての名前 → ◎（いちばん確率の高い馬）・期待値（確率 × 発走前の単勝オッズ）が線以上の馬の並び・全部の馬の確率、を返す。

    - 予想: 保存してある当日の予想の1着の確率を、レースで合計 1 にそろえた値。
    - 予想＋点数: 予想^a × exp(b × その馬の1着の段の点数 s1) を、レースで合計 1 にそろえた値（重みは ``REGULAR_WEIGHTS``。研究の H36）。
    同じレースで比べるために、予想の1着の確率か単勝オッズの無い馬がいるレース、点数の無い馬がいるレースは None（どちらの見立ても作らない）。
    使うのは、予想を作った時刻の値と、オッズを使わない点数だけ（着順・払戻・確定オッズは読まない）。
    """

    def picks(self, forecast: dict[str, Any], scores: pd.DataFrame | None) -> dict[str, dict[str, Any]] | None:
        horses = pd.DataFrame(forecast.get("horses", []))
        if scores is None or any(name not in horses.columns for name in _NEEDED) or horses[_NEEDED].isna().any().any():
            return None
        stage = scores.set_index("no")["s1"].reindex(horses["horse_no"]).to_numpy(dtype=float)
        chance = horses["win_probability"].to_numpy(dtype=float)
        if np.isnan(stage).any() or chance.sum() <= 0:
            return None
        plain = chance / chance.sum()
        lifted = plain ** REGULAR_WEIGHTS[0] * np.exp(REGULAR_WEIGHTS[1] * (stage - stage.max()))
        return {PLAIN: self._pick(horses, plain), PLUS: self._pick(horses, lifted / lifted.sum())}

    @staticmethod
    def _pick(horses: pd.DataFrame, chance: np.ndarray) -> dict[str, Any]:
        numbers, odds = horses["horse_no"].to_numpy(dtype=int), horses["win_odds"].to_numpy(dtype=float)
        top = int(np.argmax(chance))
        valued = np.flatnonzero(chance * odds >= WIN_VALUE_LINE)
        return {"◎": int(numbers[top]), "◎の確率": round(float(chance[top]), 5), "◎のオッズ": float(odds[top]),
                "期待値の馬": [{"馬番": int(numbers[at]), "確率": round(float(chance[at]), 5), "オッズ": float(odds[at])} for at in valued],
                ALL_HORSES: [{"馬番": int(number), "確率": round(float(value), 8)} for number, value in zip(numbers, chance)]}
