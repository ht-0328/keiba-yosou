"""テストで使う架空の1レース（2つのモデルの値と、同じオッズの馬が来た率の付いた表）。"""

from __future__ import annotations

import pandas as pd

from 地方の直前の買い目 import late_columns as c

#: 馬番 → （今の単勝オッズ, 当日の予想の 3着以内, 同じオッズの馬が来た率, 見立ての 3着以内, 当日の予想の 1着）。オッズの低い順が人気順。
_HORSES: dict[int, tuple[float, float, float, float, float]] = {
    1: (2.0, 0.40, 0.60, 0.20, 0.25),     # 1番人気。予想が同じオッズの馬より 20 ポイント低く、見立ては 6位 → 消
    2: (3.0, 0.55, 0.50, 0.50, 0.30),
    3: (5.0, 0.45, 0.40, 0.40, 0.15),
    4: (7.0, 0.35, 0.33, 0.30, 0.03),
    5: (9.0, 0.30, 0.28, 0.25, 0.03),
    6: (12.0, 0.25, 0.22, 0.15, 0.03),
    7: (15.0, 0.20, 0.18, 0.12, 0.03),
    8: (20.0, 0.22, 0.12, 0.45, 0.03),    # 8番人気。予想が同じオッズの馬より 10 ポイント高く、見立ては 2位 → 穴の候補
    9: (25.0, 0.10, 0.10, 0.10, 0.03),
    10: (30.0, 0.08, 0.08, 0.08, 0.03),
    11: (40.0, 0.05, 0.06, 0.05, 0.03),
    12: (50.0, 0.04, 0.05, 0.04, 0.03),
}


def race(likeness: dict[int, float], payback: dict[int, float], heads: int = 12) -> pd.DataFrame:
    """馬番の若い順に ``heads`` 頭。``likeness``・``payback`` は 馬番 → 値（無い馬は 0.1 と 0.8）。"""
    rows = [{c.HORSE_NO: no, c.ODDS_NOW: odds, c.TOP3_MODEL: top3, c.MARKET_TOP3: market, c.TOP3_FREE: free, c.WIN_MODEL: win,
             c.LIKENESS: likeness.get(no, 0.1), c.PAYBACK: payback.get(no, 0.8)}
            for no, (odds, top3, market, free, win) in _HORSES.items() if no <= heads]
    return pd.DataFrame(rows)
