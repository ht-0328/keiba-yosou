"""入口 H20: 倍率をどれだけ信じてよいかが、レースの条件で変わるか（発走前に分かるか）を見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h20_confidence_model.py

先に ``walk_forward_multipliers.py`` を動かしておく。確率 ∝ 確定の単勝^a × exp(b × 倍率の対数)、b = b0 + Σ bk × 条件（``race_conditions.py`` の8つ）。
重みは前の年までで決める。変えない形（H19）と、同じレースで比べる。市場の形を足す形は、確定オッズから作るので診断。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H20-信頼度のモデル.md`` と、馬ごとの点数（``cache/H20-信頼度を入れた倍率.parquet``）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import CACHE, OUT, REPORTS  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval  # noqa: E402
from 帯狙いの検証2027.cycles.forward_weights import ForwardResult, forward_fit  # noqa: E402
from 帯狙いの検証2027.cycles.h19_divergence_and_gain import TEST_YEARS  # noqa: E402
from 帯狙いの検証2027.cycles.race_conditions import CONDITIONS, race_conditions  # noqa: E402
from 帯狙いの検証2027.cycles.race_signals import race_table, scored_horses  # noqa: E402
from 帯狙いの検証2027.cycles.tier_table import tier_rows  # noqa: E402

_SOURCE = REPORTS / "既存モデルの改善"
#: 条件の重みを 0 に寄せる罰（1通りだけ）。市場と倍率そのものの重みには掛けない。
_PENALTY = 0.001
_MARKET_SHAPES = ("1番人気の市場の勝率（対数）", "市場の散らばり")
_GROUPS = 5


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    frame = scored_horses(CACHE, ["g_全部"])
    g = frame["g_全部"].to_numpy()
    market = np.log(frame["q_final"].to_numpy())
    conditions = race_conditions(_SOURCE, frame["row"].to_numpy(), frame["race_id"].to_numpy()).to_numpy()
    shapes = _market_shapes(frame)
    won, race_ids, years = frame["won"].to_numpy(), frame["race_id"].to_numpy(), frame["year"].to_numpy()
    fixed = forward_fit(np.column_stack([market, g]), won, race_ids, years, TEST_YEARS)
    varied = forward_fit(np.column_stack([market, g, g[:, None] * conditions]), won, race_ids, years, TEST_YEARS,
                         np.append(np.zeros(2), np.full(conditions.shape[1], _PENALTY)))
    shaped = forward_fit(np.column_stack([market, g, g[:, None] * conditions, g[:, None] * shapes]), won, race_ids, years, TEST_YEARS,
                         np.append(np.zeros(2), np.full(conditions.shape[1] + shapes.shape[1], _PENALTY)))
    base = race_table(frame, fixed.probability)
    rows = []
    for name, result in (("条件で変える（登録した形）", varied), ("条件 ＋ 市場の形で変える（診断）", shaped)):
        races = race_table(frame, result.probability)
        rows.append({"形": name, **_rounded(day_mean_interval(races["実際"].to_numpy() - base["実際"].to_numpy(), races["date"].to_numpy()))})
    races = race_table(frame, varied.probability)
    trust = _trust(frame, varied, g)
    frame.assign(e_fixed=fixed.extra, e_trust=varied.extra).loc[np.isfinite(varied.extra), ["race_id", "date", "no", "e_fixed", "e_trust"]].to_parquet(
        CACHE / "H20-信頼度を入れた倍率.parquet", index=False)
    names = ["市場", "倍率", *CONDITIONS]
    text = ["# H20 倍率をどれだけ信じてよいかを、レースの条件から当てる", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"当てたレース: {len(races)}。", "",
            "## 1. 変えない形（H19）との差（勝ち馬の対数の確率。同じレースで比べる）", "", pd.DataFrame(rows).to_markdown(index=False), "",
            "## 2. 決めた重み（年ごと。倍率の重み b0 と、条件ごとの足し引き）", "",
            pd.DataFrame([{"当てる年": year, **{name: round(float(value), 3) for name, value in zip(names, weights)}} for year, weights in varied.weights.items()]).to_markdown(index=False), "",
            "## 3. レースごとの信頼度（倍率に掛かる重み）で5つに分けたときの、変えない形の上積み（信頼度の高いレースほど、実際の上積みが大きいか）", "",
            pd.DataFrame(_trust_rows(base, trust)).to_markdown(index=False), "",
            "## 4. 条件で変えた形の、見込みの上積みの高い順に絞った段ごと", "", pd.DataFrame(tier_rows(races, races["見込み"].to_numpy(), "見込み", "実際")).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H20-信頼度のモデル.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def _market_shapes(frame: pd.DataFrame) -> np.ndarray:
    """確定の単勝の市場の形（1番人気の勝率の対数・散らばり）。確定オッズから作るので診断にだけ使う。"""
    q = frame["q_final"]
    top = np.log(q.groupby(frame["race_id"], sort=False).transform("max").to_numpy()) + 1.2
    spread = (-(q * np.log(q))).groupby(frame["race_id"], sort=False).transform("sum").to_numpy() - 2.2
    return np.column_stack([top, spread])


def _trust(frame: pd.DataFrame, varied: ForwardResult, g: np.ndarray) -> np.ndarray:
    """レースごとの信頼度 = 点数 ÷ 倍率の対数（同じレースの馬は同じ値なので、倍率の対数がいちばん大きい馬で割る）。"""
    ratio = pd.Series(np.where(np.abs(g) > 1e-9, varied.extra / np.where(np.abs(g) > 1e-9, g, 1.0), np.nan))
    return ratio.groupby(frame["race_id"].to_numpy(), sort=False).median().to_numpy()


def _trust_rows(base: pd.DataFrame, trust: np.ndarray) -> list[dict[str, object]]:
    """``trust`` は全部のレース（当てていない年は NaN）の並び。当てたレースだけを5つに分ける。"""
    known = trust[np.isfinite(trust)]
    group = pd.qcut(known, _GROUPS, labels=False)
    rows = []
    for at in range(_GROUPS):
        part = base[group == at]
        interval = day_mean_interval(part["実際"].to_numpy(), part["date"].to_numpy())
        rows.append({"信頼度の組（低い順）": at + 1, "レース": len(part), "信頼度の平均": round(float(known[group == at].mean()), 3),
                     "見込みの上積み": round(float(part["見込み"].mean()), 5), "実際の上積み": round(interval["平均"], 5),
                     "90%の幅（下）": round(interval["90%の幅（下）"], 5), "90%の幅（上）": round(interval["90%の幅（上）"], 5)})
    return rows


def _rounded(interval: dict[str, float]) -> dict[str, float]:
    return {key: (value if key == "レース" else round(value, 5)) for key, value in interval.items()}


if __name__ == "__main__":
    main()
