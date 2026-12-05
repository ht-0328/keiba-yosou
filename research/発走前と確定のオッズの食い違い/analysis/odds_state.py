"""予想し直すときの、オッズの状態。"""

from __future__ import annotations

from enum import Enum


class OddsState(Enum):
    """``label`` は人に見せる名前で、結果を書くフォルダの名前にも使う。``pool_free`` は券種の支持（材料 N）を使わないモデルで予想するか。

    - ``NOTIFIED``: 通知のときに元DB にあったオッズ（発走の約10分前）で予想する。本番の通知と同じ。
    - ``FINAL``: 確定のオッズで予想する。学習と過去の確かめ（印の成績など）と同じ。
    - ``NOTIFIED_POOL_FREE``: 通知のときの単勝オッズで、券種の支持を使わないモデルで予想する（地方の通知が直前の買い目の材料にしている形）。
    """

    NOTIFIED = ("通知のとき", False)
    FINAL = ("確定", False)
    NOTIFIED_POOL_FREE = ("通知のとき・券種なし", True)

    def __init__(self, label: str, pool_free: bool) -> None:
        self.label = label
        self.pool_free = pool_free

    @property
    def uses_final_odds(self) -> bool:
        """写しの DB を確定の状態にして予想するか（偽なら通知のときの状態）。"""
        return self is OddsState.FINAL

    @classmethod
    def parse(cls, label: str) -> OddsState:
        """名前から選ぶ。知らない名前は ``ValueError``。"""
        found = [state for state in cls if state.label == label]
        if not found:
            raise ValueError(f"オッズの状態の名前が違います: {label}（{'・'.join(state.label for state in cls)}）")
        return found[0]
