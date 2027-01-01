"""帯狙いの仮想運用の決まり（研究「帯狙いの検証2027」の docs/02・03 で決めた値。定数と、買い方の1件を表すクラスだけ）。"""

from __future__ import annotations

from dataclasses import dataclass

#: 帯の線（1レースの的中券の払戻の合計）、1点の単位、1レースの上限、1日の上限。
OBI_YEN, UNIT_YEN, RACE_BUDGET_YEN, DAY_BUDGET_YEN = 1_000_000, 100, 10_000, 20_000
#: 帯に要る金額の余裕。発走前のオッズで買ったあと、確定までにオッズが下がっても帯に届くように、狙う払戻を 100万円 × この値に置く。
MARGIN = 1.25
#: 合わせた確率の重み（市場の確率・予想の Harville・「予想 ÷ 市場」の比）。2024〜2026年に年ごとに推定した値の平均。
BLEND_WEIGHTS = (0.63214, 0.37327, 0.80971)
#: 確率の出どころの名前。
MARKET, MODEL, BLEND = "市場", "予想", "合わせた確率"


@dataclass(frozen=True)
class VirtualStrategy:
    """仮想運用で記録する買い方の1件。

    ``source`` の確率で、期待値（確率 × オッズ）が ``floor`` 以上・オッズが ``max_odds`` 未満の組を、帯の効率の順に帯に要る金額で買う。
    ``line`` は買うレースの線（1レースの帯の確率がこの値以上。None なら線なし）。``follows`` があれば、その買い方が買うレースだけを買う。
    """

    name: str
    label: str
    source: str
    floor: float = 0.0
    max_odds: float = float("inf")
    line: float | None = None
    follows: str | None = None


#: 仮想運用で記録する買い方。線は、確定オッズの検証（2018〜2020年）で1開催日あたり2レースを買う値を、余裕で割ったもの。
STRATEGIES: tuple[VirtualStrategy, ...] = (
    VirtualStrategy("合2", "合わせた確率の期待値 1.2 以上・1,000倍未満の組", BLEND, floor=1.2, max_odds=1000.0, line=0.01372 / MARGIN),
    VirtualStrategy("合", "合わせた確率で全部の組から", BLEND, line=0.01514 / MARGIN),
    VirtualStrategy("予", "予想の確率で全部の組から", MODEL, line=0.02174 / MARGIN),
    VirtualStrategy("市", "市場の確率で全部の組から（合 と同じレース。予想を使わない基準）", MARKET, follows="合"),
)
