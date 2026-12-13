"""人気馬の「普段より危ない」の線を、検証期間で決める。"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: 線の候補（危険度 = 4着以下の確率 − オッズから見た4着以下の確率。0.01 = 1ポイント）。``choose`` が使う。
CANDIDATES: tuple[float, ...] = tuple(round(value, 3) for value in np.arange(0.0, 0.205, 0.01))
#: 危険と判定する頭数の下限（これより少ない線は選ばない）。
_MIN_FLAGGED = 30
#: 人気帯ごとの、検証期間で危険とする馬の割合（危険度の高いほうから）。ここに無い人気帯には線を置かない（``choose_for``）。
FLAGGED_SHARES: dict[str, float] = {"1番人気": 0.05}


class DangerThreshold:
    """人気帯ごとに、「危険度がこの値以上なら危険」の線を検証期間で決める（既存モデルの修正計画の 1「人気馬の4着以下」）。

    危険度は「予想の4着以下の確率 − オッズから見た4着以下の確率（基準）」。同じオッズの馬より、どれだけ負けやすいか。

    本番の線（``choose_for``）は、検証期間の危険度の高いほうから、人気帯ごとに決めた割合（``FLAGGED_SHARES``）になる値。
    1番人気だけに線を置き、危険とするのは上位 5%。2〜5番人気には線を置かない。

    - 割合で決めるのは、線が学習のたびに大きく動かないようにするため。検証期間の結果でいちばん点の高い線を選ぶ決め方（``choose``）は、
      半年の検証期間のたまたまの差で、低い線（人気帯の2割以上が危険になる線）を選ぶことがあった。
    - 1番人気の上位 5% に絞るのは、消 を使う買い目（設計書「買うレースと買い目を決める」08 のレースの型と買い目）の成績で比べて、
      危険とする馬が多いほど回収率が下がったため。2〜5番人気にも線を置く形は、1番人気だけの形より下がった。

    ``choose`` は、危険とした馬の物差しの値が、同じ人気帯の全体をどれだけ上回るかを、頭数も考えて（差 × √頭数）いちばん大きくする線を
    選ぶ。研究の結果を再現するために残してある（本番の線には使わない）。
    """

    def choose_for(self, band: str, danger: pd.Series) -> float:
        """人気帯の線（検証期間の危険度の、上位 ``FLAGGED_SHARES`` の割合になる値）。

        割合を決めていない人気帯と、危険とする馬が 30頭に満たない検証データでは NaN（線を置かない）。
        """
        share = FLAGGED_SHARES.get(band)
        if share is None or len(danger) * share < _MIN_FLAGGED:
            return float("nan")
        return float(danger.astype(float).quantile(1.0 - share))

    def choose(self, danger: pd.Series, lost: pd.Series, market: pd.Series | None = None, minimum: float = 0.0) -> float:
        """検証期間の危険度と実際の4着以下（1 か 0）から、いちばん点の高い線を選ぶ。``market``（オッズから見た4着以下の確率）を渡すと、
        市場の見立てとの差で比べる。省くと4着以下率そのもので比べる。``minimum`` より低い線は選ばない。どの線も条件に合わなければ NaN。
        """
        surprise = self._surprise(lost, market)
        overall = float(surprise.mean())
        scores = {threshold: self._score(danger, surprise, threshold, overall) for threshold in CANDIDATES if threshold >= minimum}
        valid = {threshold: score for threshold, score in scores.items() if not np.isnan(score)}
        if not valid:
            return float("nan")
        return max(valid, key=valid.get)

    def _surprise(self, lost: pd.Series, market: pd.Series | None) -> pd.Series:
        """物差しの値（実際の4着以下。``market`` を渡すと、そこからオッズから見た4着以下の確率を引いたもの）。"""
        return lost.astype(float) - (0.0 if market is None else market.astype(float))

    def _score(self, danger: pd.Series, surprise: pd.Series, threshold: float, overall: float) -> float:
        flagged = surprise[danger >= threshold]
        if len(flagged) < _MIN_FLAGGED:
            return float("nan")
        return (float(flagged.mean()) - overall) * np.sqrt(len(flagged))
