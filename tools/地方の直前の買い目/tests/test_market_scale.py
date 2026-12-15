"""HarvilleTop3（単勝オッズの支持の割合 → 3着以内の確率）と MarketScale（同じオッズの馬が実際に来た率）のテスト。値は架空。"""

from __future__ import annotations

import numpy as np
import pytest

from 地方の直前の買い目 import late_columns as c
from 地方の直前の買い目.harville_top3 import HarvilleTop3
from 地方の直前の買い目.market_scale import MarketScale

from 地方の直前の買い目.testing.late_samples import material


def test_3頭なら全部の馬が3着以内_同じ割合の4頭は4分の3() -> None:
    assert HarvilleTop3().of(np.array([0.5, 0.3, 0.2])).round(9).tolist() == [1.0, 1.0, 1.0]
    assert HarvilleTop3().of(np.array([0.25] * 4)).round(9).tolist() == [0.75] * 4


def test_支持の高い馬ほど高く_全部の馬の合計は3() -> None:
    top3 = HarvilleTop3().of(np.array([0.4, 0.25, 0.15, 0.1, 0.06, 0.04]))
    assert (np.diff(top3) < 0).all() and round(float(top3.sum()), 9) == 3.0


def test_物差しは_計算値が高いほど来た率が下がらない_組の無い頭数は計算値のまま() -> None:
    rows = material(races=400, heads=9)
    scale = MarketScale.fit(rows)
    scaled = scale.attach(rows)
    assert scaled[c.MARKET_TOP3].between(0, 1).all() and len(scaled) == len(rows)
    one = scaled[scaled[c.RACE_ID] == scaled[c.RACE_ID].iloc[0]].sort_values(c.ODDS_NOW)
    assert one[c.MARKET_TOP3].is_monotonic_decreasing                                    # オッズの低い馬ほど、来た率が高い（同じはありうる）
    other = material(races=1, heads=6, seed=5)                                           # 6頭（8頭以下の組）は学んでいない
    inverse = 1 / other[c.ODDS_NOW]
    assert scale.attach(other)[c.MARKET_TOP3].round(9).tolist() == HarvilleTop3().of((inverse / inverse.sum()).to_numpy()).round(9).tolist()


def test_辞書にして戻せる_頭数の組が違えば知らせる() -> None:
    rows = material(races=200, heads=12)
    scale = MarketScale.fit(rows)
    again = MarketScale.from_dict(scale.to_dict())
    assert again.attach(rows)[c.MARKET_TOP3].tolist() == scale.attach(rows)[c.MARKET_TOP3].tolist()
    with pytest.raises(ValueError, match="fit.py"):
        MarketScale.from_dict({"頭数の組の上の端": [5, 9], "折れ線": {}})


def test_3着以内かの無い行は_物差しを作るのに使わない() -> None:
    rows = material(races=200, heads=12)
    blank = rows.assign(**{c.PLACED: rows[c.PLACED].where(rows[c.RACE_DATE] < "2024-04-01")})
    early = rows[rows[c.RACE_DATE] < "2024-04-01"]
    assert MarketScale.fit(blank).to_dict() == MarketScale.fit(early).to_dict()
    assert MarketScale.fit(blank).attach(rows)[c.MARKET_TOP3].notna().all()
