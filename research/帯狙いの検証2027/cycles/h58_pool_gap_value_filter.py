"""入口 H58: H52 の外し方（確定のオッズの見立てで期待値 1.0 を割る馬を外す）を、H57 の見立て（動き3つ ＋ 馬連・複勝の比）に替えて数える。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h58_pool_gap_value_filter.py

確率・線・期間・精算は H52 と同じ。替えるのは見立てだけ。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H58-券種の食い違いを入れた見立てで外す.md``
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.cycles.h48_final_odds_forecast import forward_forecast  # noqa: E402
from 帯狙いの検証2027.cycles.h52_forecast_value_filter import report  # noqa: E402
from 帯狙いの検証2027.cycles.h57_final_odds_with_pool_gap import MAIN, SPECS, gap_snapshot_horses, materials_of  # noqa: E402


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    report(pool_gap_ratio(), "# H58 券種の食い違いを入れた見立て（H57）で、期待値 1.0 以上の馬を外す", "H58-券種の食い違いを入れた見立てで外す.md")


def pool_gap_ratio() -> pd.DataFrame:
    """馬ごとの「10分前の市場の確率 ÷ H57 の見立ての市場の確率」（見立ての無い行は入れない）。列: race_id・no・ratio。"""
    horses = gap_snapshot_horses()
    materials = materials_of(horses)
    forecast = forward_forecast(horses, np.column_stack([materials[item] for item in SPECS[MAIN]]))[0]
    known = np.isfinite(forecast)
    return pd.DataFrame({"race_id": horses["race_id"].to_numpy()[known], "no": horses["no"].to_numpy()[known], "ratio": horses["q10"].to_numpy()[known] / forecast[known]})


if __name__ == "__main__":
    main()
