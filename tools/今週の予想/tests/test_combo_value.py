"""ComboValue（組の割安さ）のテスト。値は架空。"""

from __future__ import annotations

from typing import Any

import pytest

from 今週の予想.combo_value import ComboValue


def _forecast(market: dict[int, float], own: dict[int, float], corrected: dict[int, float]) -> dict[str, Any]:
    """馬番 → 市場の勝率・見立ての1着の確率・直した1着の確率 の予想（保存した JSON と同じ形）。"""
    horses = [{"horse_no": number, "market_win": market[number], "own_win_probability": own.get(number)} for number in market]
    return {"horses": horses, "public_rule": {"corrected": {str(number): value for number, value in corrected.items()}}}


def test_予想が市場と同じなら_どの組も割安さは1() -> None:
    shares = {1: 0.5, 2: 0.3, 3: 0.2}
    value = ComboValue.of(_forecast(shares, shares, shares))
    assert value is not None and value.field == 3
    assert value.ratio((1, 2)) == pytest.approx(1.0) and value.ratio((1, 2, 3)) == pytest.approx(1.0)


def test_組の確率は_勝つ確率から順に引いていく近似を着順の並び全部で足す() -> None:
    market = {1: 0.5, 2: 0.3, 3: 0.2}
    model = {1: 0.2, 2: 0.3, 3: 0.5}
    value = ComboValue.of(_forecast(market, model, model))
    assert value is not None
    # 予想: 0.3 × 0.5 / 0.7 + 0.5 × 0.3 / 0.5 = 0.514…、市場: 0.3 × 0.2 / 0.7 + 0.2 × 0.3 / 0.8 = 0.160…。割安さは 3.2
    assert value.ratio((2, 3)) == pytest.approx(3.2)
    assert value.ratio((1, 2, 3)) == pytest.approx(1.0)   # 3頭のレースの3頭の組は、どちらも必ず来る


def test_見立てと直した確率は_それぞれ合計1にそろえてから平均する() -> None:
    market = {1: 0.5, 2: 0.5}
    value = ComboValue.of(_forecast(market, {1: 0.6, 2: 0.2}, {1: 0.1, 2: 0.1}))   # 見立ては 0.75・0.25、直した確率は 0.5・0.5
    assert value is not None and value.model == pytest.approx({1: 0.625, 2: 0.375})


def test_単勝オッズのある馬に見立てか直した確率が欠けていれば_割安さを出さない() -> None:
    market = {1: 0.5, 2: 0.3, 3: 0.2}
    assert ComboValue.of(_forecast(market, {1: 0.5, 2: 0.3}, market)) is None
    assert ComboValue.of(_forecast(market, market, {1: 0.5, 2: 0.5})) is None
    assert ComboValue.of({"horses": []}) is None
