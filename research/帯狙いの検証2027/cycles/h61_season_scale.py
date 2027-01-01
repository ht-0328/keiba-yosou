"""入口 H61: 点数の大きさを、その年に走り終えたレースの成績で直していくと、3連単の当たった組をもっと言い当てるかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h61_season_scale.py

- 今の形: 3連単の組の確率 ∝ 市場^w × exp(c1×s1 + c2×s2 + c3×s3)（H37。重みは前の年の板で決める）。
- 直す形: 点数の項に倍率 k を掛け、k の見込みを、その年の前の開催日までのレースで更新して混ぜる（``season_scale.py``）。
- 始めの散らばりは、当てる年より前の年の成績だけで選ぶ。手で決める値は無い。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H61-その年の成績で見込みの大きさを直す.md``
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.combo_year_cache import ComboYearCache  # noqa: E402
from 帯狙いの検証2027.analysis.paths import CACHE, COMBOS, OUT  # noqa: E402
from 帯狙いの検証2027.cycles import season_scale as scale  # noqa: E402
from 帯狙いの検証2027.cycles.combo_scores import attach_scores  # noqa: E402
from 帯狙いの検証2027.cycles.conditional_logit import ConditionalLogit  # noqa: E402
from 帯狙いの検証2027.cycles.h23_narrowing_races import YEARS, race_rows, tier_summary  # noqa: E402
from 帯狙いの検証2027.cycles.h37_stage_scores_trifecta import FORMS, STAGE_COLUMNS, features_of, form_row, in_period, stage_scores  # noqa: E402

_PARTS = FORMS["段ごとの点数（登録した形）"]
FIXED, UPDATED = "今の形（k = 1 のまま）", "その年の成績で k を直す"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    scores, cache = stage_scores(), ComboYearCache(COMBOS, CACHE)
    tables: dict[str, list[pd.DataFrame]] = {FIXED: [], UPDATED: []}
    past_logs, notes, previous = [], [], None
    for year in YEARS:
        current = attach_scores(cache.load(year), scores, STAGE_COLUMNS)
        if previous is not None:
            weights = ConditionalLogit().fit(features_of(previous, _PARTS), previous[0].payout > 0, previous[0].starts[:-1], np.array([1.0, 1.0, 0.5, 0.5]))
            features, combos = features_of(current, _PARTS), current[0]
            base, tilt = features[:, 0] * weights[0], features[:, 1:] @ weights[1:]
            logs = scale.grid_winner_logs(base, tilt, combos.payout > 0, combos.starts[:-1])
            logs[np.add.reduceat((combos.payout > 0).astype(float), combos.starts[:-1]) == 0] = np.nan          # 当たりの組が板に無いレースは、更新に使わない
            if past_logs:
                spread = scale.likely_spread(past_logs)
                posteriors = scale.day_posteriors(logs, combos.dates, spread)
                tables[FIXED].append(race_rows(combos, ConditionalLogit.probability(features, weights, combos.starts[:-1])))
                tables[UPDATED].append(race_rows(combos, scale.mixed_probability(base, tilt, posteriors, combos.starts[:-1])))
                notes += _path(year, combos.dates, posteriors, spread)
                print(year, "始めの散らばり", spread, notes[-1], flush=True)
            past_logs.append(logs)
        previous = current
    joined = {name: pd.concat(parts, ignore_index=True) for name, parts in tables.items()}
    text = ["# H61 点数の大きさを、その年の成績で直していく（3連単）", "", "JV-Data 由来の値を含むため Git の対象外。", ""]
    for period in ("確かめる", "探す"):
        text += [f"# 期間: {period}（探す期間は 2023・2024年だけ。2022年は、始めの散らばりを選ぶ前の年が無い）", "",
                 pd.DataFrame([form_row(name, in_period(table, period), in_period(joined[FIXED], period)) for name, table in joined.items()]).to_markdown(index=False), ""]
        for name, table in joined.items():
            text += [f"## {name}: 見込みの回収率の高い順に絞った段ごと", "", pd.DataFrame(tier_summary(in_period(table, period))).to_markdown(index=False), ""]
    text += ["# 倍率 k の動き（その日より前までの成績での、見込みの平均と散らばり）", "", pd.DataFrame(notes).to_markdown(index=False), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H61-その年の成績で見込みの大きさを直す.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))


def _path(year: int, dates: np.ndarray, posteriors: np.ndarray, spread: float) -> list[dict[str, object]]:
    """3か月ごとの、最初の開催日と年の最後の開催日の k の見込み。"""
    chance = np.exp(posteriors)
    mean = chance @ scale.GRID
    sd = np.sqrt(np.maximum(chance @ scale.GRID**2 - mean**2, 0.0))
    frame = pd.DataFrame({"day": pd.to_datetime(dates), "k": mean, "sd": sd}).sort_values("day")
    picked = pd.concat([frame.groupby(frame["day"].dt.quarter).head(1), frame.tail(1)])
    return [{"年": year, "始めの散らばり": spread, "開催日": f"{row.day:%Y-%m-%d}", "k の平均": round(float(row.k), 3), "k の散らばり": round(float(row.sd), 3)} for row in picked.itertuples()]


if __name__ == "__main__":
    main()
