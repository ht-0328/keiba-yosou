"""レースの型のテストで使う、架空の予想（保存した JSON と同じ形の辞書）を作る。"""

from __future__ import annotations

from typing import Any

RID = "2026120509050101"


def upset_ticket(first: int, second: int) -> dict[str, Any]:
    """荒れる型の馬単の1点（``first``→``second``）。"""
    return {"rule": "馬単（荒れる型）", "ticket_type": "馬単", "combo": f"{first:02d}{second:02d}", "horses": [first, second],
            "label": f"{first}→{second}", "stake_units": 1.0, "value": 1.2, "probability": 0.01, "odds": 120.0, "dropped": ""}


def high_ticket(ticket_type: str, *horses: int) -> dict[str, Any]:
    """高配当の買い目の1点（``ticket_type`` は ワイド・3連複 など。組は ``horses`` の馬番）。"""
    return {"rule": f"{ticket_type}（高配当）", "ticket_type": ticket_type, "combo": "".join(f"{number:02d}" for number in horses),
            "horses": list(horses), "label": "-".join(str(number) for number in horses), "stake_units": 1.0, "value": 1.1,
            "probability": 0.02, "odds": 55.0, "dropped": ""}


def typed_forecast(corrected: dict[int, float], odds: dict[int, float], payout_rate: float | None = 0.5, top: int | None = None,
                   value: float | None = None, tickets: tuple[dict[str, Any], ...] = (), timing: str = "当日",
                   extras: dict[int, dict[str, Any]] | None = None) -> dict[str, Any]:
    """``corrected`` は 馬番 → 直した1着の確率、``odds`` は 馬番 → 単勝オッズ。``top``・``value`` は期待値1位の馬（公開ルールの直した ◎）とその期待値。
    ``extras`` は 馬番 → その馬に足す項目（人気・複勝の期待値・市場の見立てとの差・前からの印など。☆・注・消 を足すテストで使う）。"""
    horses = [{"horse_no": number, "horse_name": f"馬{number}", "win_odds": odds[number], "mark": "－", "probability": 0.3 - 0.01 * number,
               "place_value": 0.9, "win_value": 0.9, **(extras or {}).get(number, {})} for number in corrected]
    judged = {"ready": top is not None, "top": top, "value": value, "probability": corrected.get(top) if top is not None else None,
              "odds": odds.get(top) if top is not None else None, "partners": [], "line": 1.25, "shobu": False,
              "reason": "" if top is not None else "単勝・複勝・馬連のオッズがそろわない",
              "corrected": {str(number): probability for number, probability in corrected.items()}}
    return {"rid": RID, "title": "テスト", "timing": timing, "header": {"競馬場": "阪神", "R": 1}, "payout_rate": payout_rate, "horses": horses,
            "tickets": list(tickets), "public_rule": judged}
