"""入口 H01（診断）: 発走前のオッズで作り直した予想は、確定の市場の確率に足しても、当たる組を見分ける力が残るか。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h01_upper_bound.py

組の確率 ∝ 確定の市場^a × 発走前の予想の Harville^b × 発走前の比^c。重みは 2023〜2025年の平均で固定（この期間では決め直さない）。
確定オッズで組を選ぶので、これは買い方ではない（選び方の上限を見る診断）。出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H01-上限の診断.md``。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.blend_fitter import BlendFitter, blend_probability  # noqa: E402
from 帯狙いの検証2027.analysis.blend_weights import BlendWeights  # noqa: E402
from 帯狙いの検証2027.analysis.calibration_cells import CalibrationCells  # noqa: E402
from 帯狙いの検証2027.analysis.combo_year import ComboYear  # noqa: E402
from 帯狙いの検証2027.analysis.combo_year_cache import ComboYearCache  # noqa: E402
from 帯狙いの検証2027.analysis.paths import CACHE, COMBOS, LATE, OUT, REPORTS  # noqa: E402
from 帯狙いの検証2027.cycles.combo_parts import winner_log  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval  # noqa: E402
from 帯狙いの検証2027.cycles.decision_loader import DecisionLoader  # noqa: E402
from 帯狙いの検証2027.cycles.production_model_horses import ProductionModelHorses  # noqa: E402

_PREDICTIONS = REPORTS / "発走前のオッズで学び直す"
_SUMS = ["組の数", "当たりの見込み", "当たり", "100円ずつの払戻（口）"]


def main() -> None:
    decision = DecisionLoader(ProductionModelHorses(_PREDICTIONS), LATE, CACHE).load()
    combos = decision.combos
    weights = BlendWeights(OUT / "重み.json").for_year(2026)
    text = ["# H01 上限の診断（確定の市場の確率に、発走前の予想を足して当たる組を見分けられるか）", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"レース: {combos.race_count}（{combos.dates.min()}〜{combos.dates.max()}）。除いたレース: {decision.dropped}", "",
            f"固定した重み（2023〜2025年の平均）: {np.round(weights, 4).tolist()}", ""]
    text += ["## 1. 当たった組の対数の確率（レースごと）。確定の市場だけとの差", "", _gain_table(combos, weights).to_markdown(index=False), ""]
    text += ["## 2. この期間で重みを決め直したとき（参考。開催日の引き直しで幅）", "", _refit_table(combos).to_markdown(index=False), ""]
    text += ["## 3. 期待値の帯（合わせた確率 × 確定オッズ）ごとの当たり方", "", _cells(combos, blend_probability(combos, weights)).to_markdown(index=False), ""]
    text += ["## 4. 同じレースを、確定オッズで作った予想で数えたとき（2026年4〜9月。発走前との比べ）", "", *_final_model(combos, weights), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H01-上限の診断.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))


def _gain_table(combos: ComboYear, weights: np.ndarray) -> pd.DataFrame:
    base = winner_log(combos, combos.q.astype(np.float64))
    variants = {
        "合（確定の市場 × 発走前の予想 × 発走前の比）": weights,
        "確定の市場 × 発走前の予想（比なし）": np.array([weights[0], weights[1], 0.0]),
        "確定の市場 × 発走前の比（予想の Harville なし）": np.array([1.0, 0.0, weights[2]]),
    }
    rows = []
    for name, value in variants.items():
        gain = winner_log(combos, blend_probability(combos, value)) - base
        known = np.isfinite(gain)
        rows.append({"確率": name, **{key: round(number, 5) if isinstance(number, float) else number
                                   for key, number in day_mean_interval(gain[known], combos.dates[known]).items()}})
    return pd.DataFrame(rows)


def _refit_table(combos: ComboYear) -> pd.DataFrame:
    fitted = BlendFitter().fit(combos)
    days = np.unique(combos.dates)
    rng = np.random.default_rng(20270101)
    draws = []
    for _ in range(200):
        picked = rng.choice(days, size=len(days), replace=True)
        draws.append(BlendFitter().fit(_subset(combos, picked)))
    draws = np.array(draws)
    return pd.DataFrame({
        "重み": ["a（確定の市場）", "b（発走前の予想の Harville）", "c（発走前の比）"], "推定": fitted.round(4),
        "90%の幅（下）": np.percentile(draws, 5, axis=0).round(4), "90%の幅（上）": np.percentile(draws, 95, axis=0).round(4),
    })


def _subset(combos: ComboYear, days: np.ndarray) -> ComboYear:
    """開催日の並び（重複あり）で選び直した組の表。"""
    by_day = {day: np.flatnonzero(combos.dates == day) for day in np.unique(days)}
    races = np.concatenate([by_day[day] for day in days])
    sizes = np.diff(combos.starts)[races]
    rows = np.concatenate([np.arange(combos.starts[at], combos.starts[at + 1]) for at in races])
    starts = np.append(0, np.cumsum(sizes)).astype(np.int64)
    return ComboYear(combos.year, combos.rids[races], starts, combos.dates[races], combos.odds[rows], combos.payout[rows], combos.q[rows],
                     combos.hv[rows], combos.lr[rows], combos.h[rows], combos.m[rows], combos.pop[rows])


def _cells(combos: ComboYear, probability: np.ndarray) -> pd.DataFrame:
    table = CalibrationCells().count(combos, probability, "合").groupby(["オッズの帯", "期待値の帯"], sort=False)[_SUMS].sum().reset_index()
    table["当たり÷見込み"] = (table["当たり"] / table["当たりの見込み"]).round(3)
    table["100円ずつの回収率"] = (table["100円ずつの払戻（口）"] / table["組の数"]).round(3)
    return table.round(2)


def _final_model(combos: ComboYear, weights: np.ndarray) -> list[str]:
    """確定オッズで作った予想（組の表のとっておき）で、同じレースの差と期待値の帯を数える。"""
    final = ComboYearCache(COMBOS, CACHE).load(2026)
    shared = np.intersect1d(final.rids, combos.rids)
    pieces = []
    for name, source in (("確定オッズで作った予想", final), ("発走前のオッズで作った予想", combos)):
        part = _races(source, shared)
        blend = blend_probability(part, weights)
        gain = winner_log(part, blend) - winner_log(part, part.q.astype(np.float64))
        known = np.isfinite(gain)
        row = day_mean_interval(gain[known], part.dates[known])
        pieces += [f"### {name}（同じ {len(shared)} レース）", "", f"当たった組の対数の確率の、確定の市場だけとの差: {row}", "", _cells(part, blend).to_markdown(index=False), ""]
    return pieces


def _races(combos: ComboYear, rids: np.ndarray) -> ComboYear:
    """``rids`` のレースだけの組の表。"""
    races = np.flatnonzero(np.isin(combos.rids, rids))
    rows = np.concatenate([np.arange(combos.starts[at], combos.starts[at + 1]) for at in races])
    starts = np.append(0, np.cumsum(np.diff(combos.starts)[races])).astype(np.int64)
    return ComboYear(combos.year, combos.rids[races], starts, combos.dates[races], combos.odds[rows], combos.payout[rows], combos.q[rows],
                     combos.hv[rows], combos.lr[rows], combos.h[rows], combos.m[rows], combos.pop[rows])


if __name__ == "__main__":
    main()
