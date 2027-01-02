"""帯狙いの検証の決まり（docs/01 の定数と、金額の式だけ）。"""

from __future__ import annotations

import numpy as np

#: 帯の線（1レースの的中券の払戻の合計）。
OBI_YEN = 1_000_000
#: 1点の単位、1レースの上限、1日の上限（docs/01 の 4）。
UNIT_YEN, RACE_BUDGET_YEN, DAY_BUDGET_YEN = 100, 10_000, 20_000
#: 決める期間と、固定して評価する期間（docs/01 の 3）。
DESIGN_YEARS = tuple(range(2015, 2021))
CHECK_YEARS = tuple(range(2021, 2027))
#: 合わせた確率の重みに使う、前の年の数。
WEIGHT_YEARS = 3
#: 期待値の下限の候補（なし・1.0・1.2）と、買うレースの線を決める1開催日あたりのレース数。
VALUE_FLOORS = (0.0, 1.0, 1.2)
RACES_PER_DAY = 2.0
#: 既存の帯狙いのレース選びの線と、1,000倍の線、甲が組を作る馬の数。
OLD_SCORE_LINE, BIG_ODDS, OLD_POOL = 0.40, 1000.0, 8
#: 今の通知の ◎ の買い目の線と1点の金額（単勝・複勝・馬単・3連単）。
TOP_VALUE_LINE = 1.20
TOP_WIN_YEN, TOP_PLACE_YEN, TOP_EXACTA_YEN, TOP_TRIFECTA_YEN = 1000, 1000, 500, 100
#: 印の番号（組の表の小さい形）。
MARK_CODES = {"－": 0, "◎": 1, "○": 2, "▲": 3, "△": 4, "☆": 5, "注": 6, "消": 7}


def obi_stake(odds: np.ndarray, margin: float = 1.0) -> np.ndarray:
    """帯に要る金額（円）。100万円 × 余裕 ÷ オッズ を 100円単位に切り上げる。オッズ 0 以下は買えないので無限大。

    例: オッズ 2,500倍・余裕 1.0 → 400円。オッズ 3,000倍 → 334円 → 400円。
    """
    odds = np.asarray(odds, dtype=np.float64)
    need = np.where(odds > 0, OBI_YEN * margin / np.where(odds > 0, odds, 1.0) / UNIT_YEN, np.inf)
    # 浮動小数の誤差で 4.000000001 が 5 にならないように、わずかに引いてから切り上げる。
    return np.ceil(need - 1e-9) * UNIT_YEN
#: 結果を見てから足した案（docs/02 の 6）: 合わせた確率の期待値の下限と、オッズの上限。
SECOND_FLOOR, SECOND_MAX_ODDS = 1.2, 1000.0
#: 仮想運用の決まり（docs/02 の 7）: 帯に要る金額の余裕と、買い方ごとの（確率の出どころ, 期待値の下限, オッズの上限, 買うレースの線）。
#: 線は、確定オッズの検証（2018〜2020年）で1開催日あたり2レースを買う値。発走前のオッズに当てるときは、余裕で割る。
VIRTUAL_MARGIN = 1.25
VIRTUAL_STRATEGIES = {
    "合2": ("合", SECOND_FLOOR, SECOND_MAX_ODDS, 0.01372),
    "合": ("合", 0.0, float("inf"), 0.01514),
    "予": ("予", 0.0, float("inf"), 0.02174),
}
#: 「市」は、この買い方が買うレースだけを、市場の確率で買う。
VIRTUAL_MARKET_FOLLOWS = "合"
