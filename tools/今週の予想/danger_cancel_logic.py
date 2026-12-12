"""消の取り消しのロジック: 1着の予想が市場の見立て以上の馬は、消を取り消す。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

#: 取り消す理由の文。
REASON = "1着の予想が市場の見立て以上"


class DangerCancelLogic:
    """``horse`` は予想の1頭（``is_danger``・``win_probability``・``market_win`` を見る）。

    消は「人気馬が4着以下になるか」の予想で決める。一方で、別のモデルの「1着の予想」（``win_probability``）が、
    その馬を市場の見立て（単勝オッズから見た勝率 ``market_win``）以上に見ていることがある。この2つが食い違う消は、過去のレースでよく勝っていた
    （研究「AIとロジックの予想」の docs/03）。そういう馬は消にしない。

    - ``overrules``: 消の候補の馬（危険な人気馬の予想が線を超えた馬・独自ロジックが消の候補にした馬）を取り消すか。型の印（``DangerFirst``）が使い、
      取り消した馬は 注（ひも）止まりにする。
    - ``cancels``: 予想の JSON の印が 消 の馬（``is_danger``）を取り消すか。AI＋ロジック予想の1行（``LogicForecast``）が使う。
    """

    def overrules(self, horse: Mapping[str, Any]) -> bool:
        """1着の予想が市場の見立て以上か。値の無い馬は取り消さない。"""
        win, market = horse.get("win_probability"), horse.get("market_win")
        if win is None or market is None or win != win or market != market:
            return False
        return float(win) >= float(market)

    def cancels(self, horse: Mapping[str, Any]) -> bool:
        """消を取り消すか。消でない馬・値の無い馬は取り消さない。"""
        return bool(horse.get("is_danger")) and self.overrules(horse)
