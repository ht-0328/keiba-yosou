"""乱数の種ごとの成績の表: 種だけを変えて学んだ組ごとに、勝負のレースの数・的中・回収率を並べ、全部の組でそろったレースと割れたレースを分ける。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

from 共通.bootstrap_interval import BootstrapInterval
from 共通.render import Table

from .late_summary import LateSummary

HEADERS: tuple[str, ...] = ("組", "勝負のレース", "単勝の的中率", "単勝の回収率", "合計の回収率", "合計の回収率の95%の幅")
#: 基準の組の買い目を、全部の組でそろったレースと、割れたレースに分けた行の名前。
AGREED = "基準の組の買い目のうち、全部の組でそろったレース"
SPLIT = "基準の組の買い目のうち、組で割れたレース"
_NOTHING = "—"


class SeedSpreadTable:
    """``table`` に渡すのは、組の名前 → 成績の表（``LateSettlement.settle``。1頭1行）。先頭の組が基準（本番と同じ種）。
    「そろった」は、全部の組が、そのレースを勝負と見て、軸の馬も同じだったレース。合計は 6つの券種の合計。
    幅は、同じ開催日のレースをまとめて選び直して出す 95% の幅（``BootstrapInterval``）。組ごとの数字の開きが、乱数の種だけで動く大きさ。"""

    def __init__(self, interval: BootstrapInterval | None = None) -> None:
        self._interval = interval or BootstrapInterval(confidence=0.95)

    def table(self, settled: Mapping[str, pd.DataFrame], note: str = "") -> Table:
        base = next(iter(settled.values()))
        same = self._picked(base).isin(self._agreed(settled))
        rows = [self._row(name, part) for name, part in settled.items()]
        rows += [self._row(AGREED, base[same.to_numpy()]), self._row(SPLIT, base[~same.to_numpy()])]
        return Table(list(HEADERS), rows, title="乱数の種ごとの成績（時間の順を守った過去の成績）", note=note)

    @classmethod
    def _agreed(cls, settled: Mapping[str, pd.DataFrame]) -> set[str]:
        """全部の組が買った（レース, 軸の馬）。"""
        picked = [set(cls._picked(part)) for part in settled.values()]
        return set.intersection(*picked)

    @staticmethod
    def _picked(settled: pd.DataFrame) -> pd.Series:
        """1行ごとの「レースID:馬番」。"""
        return settled["race_id"].astype(str) + ":" + settled["horse_no"].astype(int).astype(str)

    def _row(self, label: str, settled: pd.DataFrame) -> list[Any]:
        if settled.empty:
            return [label, 0, _NOTHING, _NOTHING, _NOTHING, _NOTHING]
        cost, back = LateSummary.total(settled)
        low, high = self._interval.of(settled["day"], cost, back)
        return [label, int(settled["race_id"].nunique()), f"{(settled['win_back'] > 0).mean():.1%}",
                f"{settled['win_back'].sum() / settled['win_cost'].sum():.1%}", f"{back.sum() / cost.sum():.1%}", f"{low:.1%}〜{high:.1%}"]
