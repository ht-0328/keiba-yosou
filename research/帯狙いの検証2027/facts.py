"""入口⑤: 事実の表（百万馬券の条件・選別・上位3頭の拾い方・人気薄と危険な人気馬・組の確率の順位）を書く。元DB は読まない。

    uv run python research/帯狙いの検証2027/facts.py

出るもの（Git 対象外）: ``reports/帯狙い/2027検証/事実の表.md``。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from 帯狙いの検証2027.analysis.blend_fitter import blend_probability  # noqa: E402
from 帯狙いの検証2027.analysis.blend_weights import BlendWeights  # noqa: E402
from 帯狙いの検証2027.analysis.combo_year_cache import ComboYearCache  # noqa: E402
from 帯狙いの検証2027.analysis.fact_tables import FactTables  # noqa: E402
from 帯狙いの検証2027.analysis.paths import CACHE, COMBOS, EXACTA_PAYOUT, HORSES, LAST_YEAR, OUT, RACE_TABLES, UPSET  # noqa: E402
from 帯狙いの検証2027.analysis.race_table import RaceTable  # noqa: E402
from 帯狙いの検証2027.analysis.top_combo_hits import COUNTS, TopComboHits  # noqa: E402


def main() -> None:
    races = RaceTable(HORSES, UPSET, EXACTA_PAYOUT)
    facts = FactTables(RACE_TABLES, races.horses, pd.read_parquet(UPSET))
    text = ["# 事実の表（中央の平地。確定オッズ・学習に使っていない期間の予測）", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            "## 1. 百万馬券（3連単の払戻 100万円以上）に共通するレース条件", "", facts.conditions(), "",
            "## 2. 百万馬券になるレースを事前に選べるか", "", facts.selection(), "",
            "## 3. 今の予想は上位3頭をどこまで拾えているか", "", facts.coverage(), "",
            "## 4. 人気薄（10番人気以下）が来る条件", "", facts.longshots(), "",
            "## 5. 危険な人気馬の判定", "", facts.dangers(), "",
            "## 6. 3連単の組の確率の順位（上位 N組に当たりが入ったレースの割合）", "", _top_hits().to_markdown(index=False), ""]
    (OUT / "事実の表.md").write_text("\n".join(text), encoding="utf-8", newline="\n")


def _top_hits() -> pd.DataFrame:
    weights, cache, counter = BlendWeights(OUT / "重み.json"), ComboYearCache(COMBOS, CACHE), TopComboHits()
    rows = []
    for year in range(weights.first_year(), LAST_YEAR + 1):
        combos = cache.load(year)
        sources = {"市": combos.q.astype(np.float64), "予": combos.hv.astype(np.float64), "合": blend_probability(combos, weights.for_year(year))}
        for source, chance in sources.items():
            hits = counter.count(combos, chance)
            rows.append({"年": year, "確率": source, "レース": combos.race_count, **{f"上位{size}組": round(hits[size] / combos.race_count, 4) for size in COUNTS}})
        print(year, flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
