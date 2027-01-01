"""入口（見積もり）: 確かめるのに要るレースの数と、封をした期間で決着する見込みを、研究の期間で出た差と幅から計算する。データは読まない。

    uv run python research/帯狙いの検証2027/cycles/evidence_budget.py

- 差の見積もりは、台帳（docs/04）に書いた「確かめる期間の平均と 90% の幅」だけを使う。本当の差がその平均どおりだとしたときの数。
- 回収率の見積もりは、1レースに決まった金額を使い、当たれば決まった倍率で戻る買い方の計算。
- 次に値を固定する案を選ぶ前に見る（いまの大きさでは確かめられない案を固定しない）。封をした期間の結果は使わない。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/確かめるのに要るレース.md``
"""

from __future__ import annotations

import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import OUT  # noqa: E402

#: 比べるもの → （差の平均, 90% の幅の下, 上, その差を数えたレース, 1年に数えられるレース）。台帳の値。
GAPS = {
    "H40 3連単: 段ごとの点数を足した形 − 確定の市場": (0.0270, 0.0217, 0.0322, 5803, 3400),
    "H41 3連複: 割安の組の回収率 − 100%": (0.121, 0.002, 0.245, 5767, 3400),
    "H42 通常予想: 点数を足した形 − 予想そのまま": (0.0148, 0.0103, 0.0195, 2473, 3400),
    "H59 確定オッズの見立て: 券種の差あり − 動きだけ": (0.0052, 0.0049, 0.0056, 2562, 3400),
    "H49 3連単: 3着の段に専用モデルを足した形 − 今の形": (0.0013, 0.0000, 0.0025, 5803, 3400),
    "H33 1着の軸に置いた組の回収率 − そうでない組": (0.18, -0.01, 0.37, 5803, 3400),
    "H58 見立てで残した馬の回収率 − 外した馬": (0.047, -0.162, 0.253, 1910, 2000),
}
#: 封をした期間のレースの数（およそ）と、その期間で数える案の数で割った線。
SEALED_RACES, SEALED_LINE = 1600, 0.05 / 4
#: いつ見てもよい数え方で、案が1つのときに元手が届けばよい倍率（1 ÷ 0.05）。
ONE_CASE = 20.0
#: 買い方の名前 → 当たったときに戻る倍率。見積もる本当の回収率。
PAYBACKS = {"単勝 5倍くらいを1点（通常予想）": 5.0, "1万円で、当たれば 115万円（帯狙い）": 115.0}
RATES = (1.05, 1.1, 1.2, 1.5, 2.0, 3.0)
_HALF_WIDTH = NormalDist().inv_cdf(0.95)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    text = ["# 確かめるのに要るレースの見積もり", "", "台帳の差と幅から計算した見積もり（結果を読んだものではない）。「線」は、封をした期間が 0.05 ÷ 4、いつ見てもよい数え方が 20倍（案が1つ）。", "",
            "## 差を確かめる", "", pd.DataFrame([gap_row(name, *values) for name, values in GAPS.items()]).to_markdown(index=False), "",
            "## 回収率が 100% を超えることを確かめる", "", pd.DataFrame(payback_rows()).to_markdown(index=False), ""]
    path = OUT / "研究" / "確かめるのに要るレース.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))


def gap_row(name: str, mean: float, low: float, high: float, races: int, yearly: int) -> dict[str, object]:
    """1つの差の、封をした期間で線を超える見込み・いつ見てもよい数え方で要るレース・1年で確かめられるいちばん小さい差。"""
    spread = (high - low) / 2.0 / _HALF_WIDTH * np.sqrt(races)
    needed = needed_races(mean, spread, ONE_CASE)
    return {"比べるもの": name, "差の平均": mean, "1レースの散らばり": round(spread, 3), "封をした期間で線を超える見込み": f"{pass_chance(mean, spread, SEALED_RACES, SEALED_LINE):.0%}",
            "要るレース": f"{needed:,.0f}", "要る年数": round(needed / yearly, 1), "1年で確かめられるいちばん小さい差": round(spread * np.sqrt(2.0 * np.log(ONE_CASE) / yearly), 4)}


def pass_chance(mean: float, spread: float, races: int, line: float) -> float:
    """本当の差が ``mean`` のとき、``races`` レースで1回だけ数えて、片側の p 値が ``line`` を下回る見込み。"""
    return NormalDist().cdf(mean * np.sqrt(races) / spread - NormalDist().inv_cdf(1.0 - line))


def needed_races(mean: float, spread: float, line: float) -> float:
    """本当の差が ``mean`` のとき、いつ見てもよい数え方の元手が ``line`` 倍に届くまでのレースの数の目安（1レースの伸び ≈ 平均² ÷ (2 × 二乗の平均)）。"""
    return np.log(line) * 2.0 * (spread**2 + mean**2) / mean**2


def payback_races(odds: float, rate: float, line: float) -> float:
    """当たれば ``odds`` 倍・本当の回収率 ``rate`` の買い目を、毎回いちばん良い割合（(回収率 − 1) ÷ (倍率 − 1)）で買って、元手が ``line`` 倍に届くまでの回数。"""
    hit, share = rate / odds, (rate - 1.0) / (odds - 1.0)
    return np.log(line) / (hit * np.log1p(share * (odds - 1.0)) + (1.0 - hit) * np.log1p(-share))


def payback_rows() -> list[dict[str, object]]:
    rows = []
    for name, odds in PAYBACKS.items():
        for rate in RATES:
            races = payback_races(odds, rate, ONE_CASE)
            rows.append({"買い方": name, "本当の回収率": f"{rate:.0%}", "要るレース": f"{races:,.0f}", "毎週の全レースで買うときの年数": round(races / 3400, 1), "年に 12レースだけ買うときの年数": round(races / 12),
                         "年 12レースで1回以上当たる確率": f"{1.0 - (1.0 - rate / odds) ** 12:.0%}"})
    return rows


if __name__ == "__main__":
    main()
