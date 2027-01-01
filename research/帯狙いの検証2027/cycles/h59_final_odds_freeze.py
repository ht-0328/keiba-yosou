"""入口 H59 の準備: 確定の単勝のオッズの見立て（H57 の形と H48 の形）の重みを、研究の期間の断面の全部で決めて固定する。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h59_final_odds_freeze.py

- 使うのは、発走 120・60・30・10分前の断面と、発走前の馬連・複勝の比がそろったレース（2025年9月6日〜2026年12月13日）。
- 重みは、確定の市場との交差エントロピーで決める（H48・H57 と同じ）。
- 封をした期間（2027年1月3日〜6月30日）の確かめ H59 は、この重みをそのまま使って、期間の終わりに1回だけ数える。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/固定した値/確定オッズの見立ての重み.json``。1回作ったら作り直さない。
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import OUT  # noqa: E402
from 帯狙いの検証2027.cycles.forward_weights import race_starts  # noqa: E402
from 帯狙いの検証2027.cycles.h57_final_odds_with_pool_gap import BASE, MAIN, SPECS, gap_snapshot_horses, materials_of  # noqa: E402
from 帯狙いの検証2027.cycles.market_forecast_logit import MarketForecastLogit  # noqa: E402
from 帯狙いの検証2027.cycles.research_period import FIX_DAY, check_research_dates  # noqa: E402

#: 固定した重みの置き場所。
FILE = OUT / "固定した値" / "確定オッズの見立ての重み.json"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if FILE.exists():
        print(f"固定した重みがすでにある（作り直さない）: {FILE}")
        return
    if date.today() > FIX_DAY:
        raise SystemExit(f"値を固定する日（{FIX_DAY}）を過ぎている。封をした期間が始まったあとに、重みを決め直さない")
    FILE.parent.mkdir(parents=True, exist_ok=True)
    FILE.write_text(json.dumps(fixed_weights(), ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print(FILE.read_text(encoding="utf-8"))


def fixed_weights() -> dict[str, object]:
    """形の名前 → 材料の名前と重み。重みを決めたレースの数と期間も付ける。"""
    horses = gap_snapshot_horses()
    check_research_dates(horses["date"], "確定オッズの見立ての重みを決める表")
    materials = materials_of(horses)
    race, target = horses["race"].to_numpy(), horses["q_final"].to_numpy()
    forms = {}
    for name in (MAIN, BASE):
        features = np.column_stack([materials[item] for item in SPECS[name]])
        weights = MarketForecastLogit().fit(features, target, race_starts(race), np.eye(features.shape[1])[0])
        forms[name] = {"材料": SPECS[name], "重み": [float(value) for value in weights]}
    return {"固定した日": str(date.today()), "重みを決めたレース": int(horses["race"].nunique()), "最初の日": f"{horses['date'].min():%Y-%m-%d}", "最後の日": f"{horses['date'].max():%Y-%m-%d}",
            "式": "確定の市場の見立て ∝ exp(材料 · 重み)。先頭の材料は 10分前の単勝の市場の確率の対数。動きは市場の確率の比の対数", "形": forms}


if __name__ == "__main__":
    main()
