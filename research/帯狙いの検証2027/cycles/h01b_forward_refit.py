"""入口 H01 の続き（診断）: 前の期間で決めた重みを後の期間に当てて、発走前の比が確定の市場に足して効くかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h01b_forward_refit.py

形は3つ。「市場だけ」= 確定の市場^a、「市場と比」= 確定の市場^a × 発走前の比^c、「全部」= さらに発走前の予想の Harville^b。
確定オッズで組を選ぶので、買い方ではない。出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H01b-前の期間の重みを後に当てる.md``。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.blend_fitter import BlendFitter, blend_probability  # noqa: E402
from 帯狙いの検証2027.analysis.combo_year import ComboYear  # noqa: E402
from 帯狙いの検証2027.analysis.paths import CACHE, LATE, OUT, REPORTS  # noqa: E402
from 帯狙いの検証2027.cycles.combo_parts import between, take_races, winner_log, without  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval  # noqa: E402
from 帯狙いの検証2027.cycles.decision_loader import DecisionLoader  # noqa: E402
from 帯狙いの検証2027.cycles.production_model_horses import ProductionModelHorses  # noqa: E402

#: （重みを決める期間, 当てる期間）。
_FOLDS = ((("2026-04-01", "2026-06-30"), ("2026-07-01", "2026-09-30")), (("2026-04-01", "2026-09-30"), ("2026-10-01", "2026-12-31")))
_FORMS = {"市場だけ": ("hv", "lr"), "市場と比": ("hv",), "全部": ()}
#: 期待値の下限と、オッズの帯（確定オッズ）。
_FLOORS = (0.85, 1.0, 1.2, 1.5)
_BANDS = ((100.0, 1000.0), (1000.0, 10000.0))


def main() -> None:
    combos = DecisionLoader(ProductionModelHorses(REPORTS / "発走前のオッズで学び直す"), LATE, CACHE).load().combos
    text = ["# H01b 前の期間で決めた重みを後の期間に当てる（確定の市場に、発走前の比を足して効くか。診断）", "", "JV-Data 由来の値を含むため Git の対象外。", ""]
    parts, weights_rows = {name: [] for name in _FORMS}, []
    for fit_span, test_span in _FOLDS:
        train, test = take_races(combos, between(combos, *fit_span)), take_races(combos, between(combos, *test_span))
        base = winner_log(test, test.q.astype(np.float64))
        for name, dropped in _FORMS.items():
            weights = BlendFitter().fit(without(train, *dropped))
            probability = blend_probability(without(test, *dropped), weights)
            parts[name].append((test, probability, winner_log(test, probability) - base))
            weights_rows.append({"決める期間": "〜".join(fit_span), "当てる期間": "〜".join(test_span), "形": name, "レース（決める）": train.race_count,
                                 "a": round(weights[0], 4), "b": round(weights[1], 4), "c": round(weights[2], 4)})
    text += ["## 1. 決めた重み", "", pd.DataFrame(weights_rows).to_markdown(index=False), ""]
    text += ["## 2. 当てる期間の、当たった組の対数の確率（確定の市場そのままとの差。2つの期間を合わせた）", "", _gains(parts).to_markdown(index=False), ""]
    text += ["## 3. 当てる期間の、期待値（確率 × 確定オッズ）の下限ごとの当たり方", "", _values(parts).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H01b-前の期間の重みを後に当てる.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))


def _gains(parts: dict[str, list[tuple[ComboYear, np.ndarray, np.ndarray]]]) -> pd.DataFrame:
    rows = []
    stacked = {name: (np.concatenate([gain for _, _, gain in folds]), np.concatenate([test.dates for test, _, _ in folds])) for name, folds in parts.items()}
    for name, (gain, dates) in stacked.items():
        rows.append({"比べ": f"{name} − 確定の市場そのまま", **_rounded(day_mean_interval(gain[np.isfinite(gain)], dates[np.isfinite(gain)]))})
    for name in ("市場と比", "全部"):
        extra = stacked[name][0] - stacked["市場だけ"][0]
        known = np.isfinite(extra)
        rows.append({"比べ": f"{name} − 市場だけ", **_rounded(day_mean_interval(extra[known], stacked[name][1][known]))})
    return pd.DataFrame(rows)


def _values(parts: dict[str, list[tuple[ComboYear, np.ndarray, np.ndarray]]]) -> pd.DataFrame:
    rows = []
    for name, folds in parts.items():
        odds = np.concatenate([test.odds.astype(np.float64) for test, _, _ in folds])
        chance = np.concatenate([probability for _, probability, _ in folds])
        pay = np.concatenate([test.payout.astype(np.float64) / 100.0 for test, _, _ in folds])
        for low, high in _BANDS:
            for floor in _FLOORS:
                picked = (chance * odds >= floor) & (odds >= low) & (odds < high)
                rows.append({"形": name, "確定オッズ": f"{low:g}〜{high:g}倍", "期待値の下限": floor, "組の数": int(picked.sum()),
                             "当たりの見込み": round(float(chance[picked].sum()), 1), "当たり": int((picked & (pay > 0)).sum()),
                             "100円ずつの回収率": round(float(pay[picked].sum() / max(picked.sum(), 1)), 3)})
    return pd.DataFrame(rows)


def _rounded(row: dict[str, float]) -> dict[str, float]:
    return {key: round(value, 5) if isinstance(value, float) else value for key, value in row.items()}


if __name__ == "__main__":
    main()
