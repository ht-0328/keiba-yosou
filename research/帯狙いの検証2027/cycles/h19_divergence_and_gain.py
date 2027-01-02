"""入口 H19: 市場との食い違いの大きいレースほど、実際の上積みが大きいか（見込みどおりか）を見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h19_divergence_and_gain.py

先に ``walk_forward_multipliers.py`` を動かしておく。確率 ∝ 確定の単勝^a × exp(b × 倍率の対数)（a・b は前の年までで決める）。
レースごとの「見込みの上積み」= Σ 確率 × log(確率 ÷ 市場) を自信度と見て、実際の上積み（勝ち馬の対数の確率の、市場との差）と並べる。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H19-市場との食い違いと上積み.md``。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import CACHE, OUT  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval, day_ratio_interval, day_slope_interval  # noqa: E402
from 帯狙いの検証2027.cycles.forward_weights import forward_fit  # noqa: E402
from 帯狙いの検証2027.cycles.race_signals import race_table, scored_horses  # noqa: E402
from 帯狙いの検証2027.cycles.tier_table import tier_masks, tier_rows  # noqa: E402

#: 当てる年（重みは、それより前の当てた年で決める。いちばん前の 2020年は重みを決めるのにだけ使う）。
TEST_YEARS = (2021, 2022, 2023, 2024, 2025, 2026)
VALUE_LINE = 1.1


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    frame = scored_horses(CACHE, ["g_全部"])
    features = np.column_stack([np.log(frame["q_final"].to_numpy()), frame["g_全部"].to_numpy()])
    result = forward_fit(features, frame["won"].to_numpy(), frame["race_id"].to_numpy(), frame["year"].to_numpy(), TEST_YEARS)
    races = race_table(frame, result.probability)
    slope = day_slope_interval(races["見込み"].to_numpy(), races["実際"].to_numpy(), races["date"].to_numpy())
    text = ["# H19 市場との食い違いの大きいレースほど、実際の上積みが大きいか", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"当てたレース: {len(races)}（{TEST_YEARS[0]}年〜{TEST_YEARS[-1]}年）。決めた重み（市場・倍率）: "
            + str({year: [round(float(value), 2) for value in weights] for year, weights in result.weights.items()}), "",
            "## 1. 年ごとの実際の上積み（勝ち馬の対数の確率の、確定の市場との差）", "", pd.DataFrame(_year_rows(races)).to_markdown(index=False), "",
            "## 2. 実際の上積みを、見込みの上積みに回帰した傾き（1 なら見込みどおり）", "", pd.DataFrame([_rounded(slope)]).to_markdown(index=False), "",
            "## 3. 見込みの上積みの高い順に絞った段ごと", "", pd.DataFrame(tier_rows(races, races["見込み"].to_numpy(), "見込み", "実際")).to_markdown(index=False), "",
            f"## 4. 段ごとの、合わせた確率 ÷ 市場 が {VALUE_LINE} 以上の馬を確定オッズで 100円ずつ買ったとき", "",
            pd.DataFrame(value_rows(frame, result.probability, races)).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H19-市場との食い違いと上積み.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def _year_rows(races: pd.DataFrame) -> list[dict[str, object]]:
    rows = [{"年": "合計", **_rounded(day_mean_interval(races["実際"].to_numpy(), races["date"].to_numpy()))}]
    for year, part in races.groupby("year"):
        rows.append({"年": str(year), **_rounded(day_mean_interval(part["実際"].to_numpy(), part["date"].to_numpy()))})
    return rows


def value_rows(frame: pd.DataFrame, probability: np.ndarray, races: pd.DataFrame) -> list[dict[str, object]]:
    """段ごとに、倍率の高い馬の数・当たり・見込み（合わせた確率・市場）・回収率。"""
    ratio = probability / frame["q_final"].to_numpy()
    rows = []
    for share, kept in tier_masks(races["見込み"].to_numpy(), races["year"].to_numpy()).items():
        chosen = frame[frame["race_id"].isin(races["race_id"][kept]) & (ratio >= VALUE_LINE)]
        pay = np.where(chosen["won"], chosen["final_odds"], 0.0)
        interval = day_ratio_interval(pay, np.ones(len(chosen)), chosen["date"].to_numpy())
        rows.append({"残す割合": share, "頭": len(chosen), "的中": int(chosen["won"].sum()), "見込みの的中": round(float(probability[chosen.index].sum()), 1),
                     "市場の見込み": round(float(chosen["q_final"].sum()), 1), "回収率": round(interval["比"], 3),
                     "90%の幅（下）": round(interval["90%の幅（下）"], 3), "90%の幅（上）": round(interval["90%の幅（上）"], 3)})
    return rows


def _rounded(interval: dict[str, float]) -> dict[str, float]:
    return {key: (value if key == "レース" else round(value, 5)) for key, value in interval.items()}


if __name__ == "__main__":
    main()
