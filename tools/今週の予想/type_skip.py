"""型の買い目の見送り: 展開のロジックに当たれば ◎ の買い目を、クラスのロジックに当たれば ◎ と ☆ の買い目を見送る。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from 今週の予想.forecast_columns import HORSE_NO, STYLE
from 今週の予想.open_class_logic import OpenClassLogic
from 今週の予想.slow_pace_logic import SlowPaceLogic


@dataclass(frozen=True)
class TypeSkip:
    """``pace`` は展開のロジック（``SlowPaceLogic``）に当たった理由、``open_class`` はクラスのロジック（``OpenClassLogic``）に当たった理由
    （当たらなければ空）。

    - 展開: 逃げ・先行が少なく ◎ が差し・追込のレース。◎ が届きにくいので、◎ の買い目（単勝・複勝・馬単・3連単）だけを見送る。
    - クラス: オープン以上のレース。力の近い馬がそろうので、型の買い目（◎ の買い目と ☆ の買い目）を見送る。
    大荒れ・超荒れの買い目は、どちらに当たっても見送らない。推定脚質は、予想の JSON の馬の ``style``。無い予想（前の版）は ``styles`` を使う。
    線の決め方と過去の成績は、設計書「買うレースと買い目を決める」08 の 2 の「レースの型と買い目」。
    """

    pace: str = ""
    open_class: str = ""

    @classmethod
    def of(cls, forecast: dict[str, Any], top: int | None, styles: Mapping[int, str] | None = None) -> TypeSkip:
        horses = forecast.get("horses") or []
        found = _saved_styles(forecast) or dict(styles or {})
        pace_logic, class_logic = SlowPaceLogic(), OpenClassLogic()
        pace = pace_logic.reason(found, len(horses), top) if pace_logic.skips(found, len(horses), top) else ""
        class_name = str((forecast.get("header") or {}).get("クラス", ""))
        return cls(pace, class_logic.reason(class_name) if class_logic.skips(class_name) else "")

    @property
    def top_reason(self) -> str:
        """◎ の買い目を見送る理由（展開とクラスの両方に当たれば展開）。見送らなければ空。"""
        return self.pace or self.open_class

    @property
    def star_reason(self) -> str:
        """☆ の買い目を見送る理由。見送らなければ空。"""
        return self.open_class


def _saved_styles(forecast: dict[str, Any]) -> dict[int, str]:
    """予想の JSON に残した推定脚質（馬番 → 逃げ・先行・差し・追込）。残していない予想は空。"""
    return {int(horse[HORSE_NO]): str(horse[STYLE]) for horse in forecast.get("horses") or []
            if horse.get(HORSE_NO) is not None and isinstance(horse.get(STYLE), str)}
