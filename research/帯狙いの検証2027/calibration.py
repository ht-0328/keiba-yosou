"""入口③: 組の確率（市場・予想・合わせたもの）が、オッズの帯 × 期待値の帯ごとに実際の当たりと合うかを数える。元DB は読まない。

    uv run python research/帯狙いの検証2027/calibration.py

出るもの（Git 対象外）: ``reports/帯狙い/2027検証/組の確率の当たり方.csv``（年ごと）・``組の確率の当たり方.md``（期間ごと）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from 帯狙いの検証2027.analysis.blend_fitter import blend_probability  # noqa: E402
from 帯狙いの検証2027.analysis.blend_weights import BlendWeights  # noqa: E402
from 帯狙いの検証2027.analysis.calibration_cells import CalibrationCells  # noqa: E402
from 帯狙いの検証2027.analysis.combo_year_cache import ComboYearCache  # noqa: E402
from 帯狙いの検証2027.analysis.obi_rules import CHECK_YEARS, DESIGN_YEARS  # noqa: E402
from 帯狙いの検証2027.analysis.paths import CACHE, COMBOS, LAST_YEAR, OUT  # noqa: E402

_SUMS = ["組の数", "当たりの見込み", "当たり", "100円ずつの払戻（口）", "帯の金額の投資", "帯の金額の払戻"]


def main() -> None:
    weights, cache, cells = BlendWeights(OUT / "重み.json"), ComboYearCache(COMBOS, CACHE), CalibrationCells()
    parts = []
    for year in range(weights.first_year(), LAST_YEAR + 1):
        combos = cache.load(year)
        sources = {"市": combos.q.astype(np.float64), "予": combos.hv.astype(np.float64), "合": blend_probability(combos, weights.for_year(year))}
        parts += [cells.count(combos, chance, source) for source, chance in sources.items()]
        print(year, flush=True)
    frame = pd.concat(parts, ignore_index=True)
    frame.to_csv(OUT / "組の確率の当たり方.csv", index=False, encoding="utf-8-sig")
    text = ["# 組の確率の当たり方（3連単・確定オッズ）", "", "JV-Data 由来の値を含むため Git の対象外。", ""]
    for title, years in (("線を決める期間", DESIGN_YEARS), ("固定して評価する期間", CHECK_YEARS)):
        inside = frame[frame["年"].isin(years)]
        table = inside.groupby(["確率", "オッズの帯", "期待値の帯"], sort=False)[_SUMS].sum().reset_index()
        table["当たり÷見込み"] = (table["当たり"] / table["当たりの見込み"]).round(3)
        table["100円ずつの回収率"] = (table["100円ずつの払戻（口）"] / table["組の数"]).round(3)
        table["帯の金額の回収率"] = (table["帯の金額の払戻"] / table["帯の金額の投資"]).round(3)
        text += [f"## {title}（{inside['年'].min()}〜{inside['年'].max()}年）", "", table.round(1).to_markdown(index=False), ""]
    (OUT / "組の確率の当たり方.md").write_text("\n".join(text), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
