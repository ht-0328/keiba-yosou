"""この研究のテストで使う、架空の予想と架空の通知のレース。"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from 発走前と確定のオッズの食い違い.analysis.notified_race import NotifiedRace

#: 合成DB で結果と払戻のあるレース（2024-04-06 東京 1R。馬番4 が1着、馬番2 が2着、馬番3 が3着）。
FINISHED = "2024040605010101"
#: 架空の印。馬番 → 印。
MARKS: dict[int, str] = {1: "◎", 2: "○", 3: "▲", 4: "△", 5: "消", 6: "－"}


def forecast(rid: str = FINISHED, *, marks: dict[int, str] | None = None, made_at: str = "2024-04-06T09:51:00",
             timing: str = "当日", post: str = "10:00", scale: float = 1.0, grade: str = "A", pool_free: bool = False) -> dict[str, Any]:
    """架空の予想。``scale`` は単勝オッズに掛ける倍率（オッズの状態の違いの代わり）。確率は馬番が小さいほど高い。"""
    day = f"{rid[:4]}-{rid[4:6]}-{rid[6:8]}"
    horses = [
        {"horse_no": number, "mark": mark, "probability": round(0.6 - 0.08 * number, 3), "win_probability": round(0.3 - 0.04 * number, 3),
         "win_odds": round(2.0 * number * scale, 2), "market_win": round(0.4 / number, 3), "win_value": round((0.3 - 0.04 * number) * 2.0 * number * scale, 3)}
        for number, mark in (marks or MARKS).items()
    ]
    return {"rid": rid, "timing": timing, "made_at": made_at, "pool_free": pool_free, "rank": grade, "header": {"日付": day, "発走": post},
            "horses": horses, "tickets": []}


def notified(rid: str = FINISHED, made_at: str = "2024-04-06T09:51:00", post: str = "2024-04-06T10:00:00") -> NotifiedRace:
    return NotifiedRace(rid, datetime.fromisoformat(made_at), datetime.fromisoformat(post))
