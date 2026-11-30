"""RecommendedWide（推奨買目: 高配当のワイドのうち ◎ と印の馬の組）のテスト。値は架空。"""

from __future__ import annotations

from typing import Any

from 今週の予想.recommended_wide import RecommendedWide

_CONDITIONS = {"ready": True, "value_line": 1.05, "max_points": 10, "high_lines": {"ワイド": 10.0}}


def _wide(first: int, second: int, dropped: str = "", rule: str = "ワイド（高配当）") -> dict[str, Any]:
    return {"rule": rule, "ticket_type": "ワイド", "combo": f"{first:02d}{second:02d}", "horses": [first, second],
            "label": f"{first}-{second}", "odds": 12.0, "value": 1.1, "dropped": dropped}


def _forecast(tickets: list[dict[str, Any]], timing: str = "当日", conditions: dict[str, Any] | None = _CONDITIONS) -> dict[str, Any]:
    horses = [{"horse_no": 3, "mark": "◎"}, {"horse_no": 9, "mark": "○"}, {"horse_no": 12, "mark": "注"},
              {"horse_no": 5, "mark": "－"}, {"horse_no": 7, "mark": "消"}, {"horse_no": 1, "mark": "☆"}]
    forecast = {"timing": timing, "horses": horses, "tickets": tickets}
    return {**forecast, "high_payout": conditions} if conditions is not None else forecast


def test_高配当のワイドのうち_本命と印の馬の組だけを選ぶ() -> None:
    tickets = [_wide(3, 9), _wide(3, 12), _wide(3, 5), _wide(3, 7), _wide(9, 12), _wide(1, 3, rule="馬連（高配当）")]
    found = RecommendedWide.of(_forecast(tickets))
    assert [ticket["combo"] for ticket in found.tickets] == ["0309", "0312"]
    assert found.points == 2 and found.yen == 200
    assert found.stakes() == [("ワイド", "0309", 100), ("ワイド", "0312", 100)]


def test_文は_流しの形と金額の1行() -> None:
    line = RecommendedWide.of(_forecast([_wide(3, 9), _wide(3, 12)])).line()
    assert line.startswith("推奨買目（ワイド ◎−印）: ワイド ")
    assert "3" in line and "9" in line and "12" in line
    assert line.endswith("各 100円（2点 200円）")
    assert RecommendedWide.of(_forecast([_wide(3, 9)])).line() == "推奨買目（ワイド ◎−印）: ワイド 3-9 100円"


def test_外した点は買わない() -> None:
    found = RecommendedWide.of(_forecast([_wide(3, 9, dropped="トリガミ")]))
    assert found.points == 0 and found.stakes() == []
    assert found.line() == "推奨買目（ワイド ◎−印）: なし（高配当のワイドに ◎ と印の馬の組が無い）"


def test_当日でない予想と前の版の予想は理由つきのなし() -> None:
    assert RecommendedWide.of(_forecast([_wide(3, 9)], timing="前日")).reason == "当日の予想で出す"
    assert RecommendedWide.of(_forecast([_wide(3, 9)], conditions=None)).reason == "この予想には入っていない（前の版の予想）"
    not_ready = RecommendedWide.of(_forecast([_wide(3, 9)], conditions={"ready": False}))
    assert not_ready.reason == "高配当の予想の学習済みモデルが無い" and not_ready.points == 0


def test_本命がいなければなし() -> None:
    forecast = _forecast([_wide(3, 9)])
    forecast["horses"] = [{"horse_no": 3, "mark": "○"}, {"horse_no": 9, "mark": "▲"}]
    assert RecommendedWide.of(forecast).reason == "◎ がいない"
