"""入口 H53: 着順の段を1つにまとめて学んだモデルの段の点数を、確定の3連単の市場に足すと、今の段の点数（H37）より当たる組を見分けられるかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h53_unified_stages.py

- 先に ``h53_unified_models.py``・``h45_place_models.py``・``h37_stage_scores_trifecta.py`` を動かしておく。
- 統合の形の点数は、段ごとに、統合したモデルのその段の出力（系統 5つ）だけを、前の年までの重みで重ねたもの。3連単の形・重みの決め方は H37 と同じ。
- 並べる形: H49 の形（今の 10個に段の専用のモデルを足す）。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H53-統合モデルを3連単に.md``
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.combo_year_cache import ComboYearCache  # noqa: E402
from 帯狙いの検証2027.analysis.paths import CACHE, COMBOS, OUT  # noqa: E402
from 帯狙いの検証2027.cycles.combo_scores import attach_scores  # noqa: E402
from 帯狙いの検証2027.cycles.conditional_logit import ConditionalLogit  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval  # noqa: E402
from 帯狙いの検証2027.cycles.h23_narrowing_races import YEARS as COMBO_YEARS  # noqa: E402
from 帯狙いの検証2027.cycles.h23_narrowing_races import race_rows  # noqa: E402
from 帯狙いの検証2027.cycles.h27_family_variants import YEARS  # noqa: E402
from 帯狙いの検証2027.cycles.h29_finish_stages import T_COLUMNS  # noqa: E402
from 帯狙いの検証2027.cycles.h37_stage_scores_trifecta import build_stage_scores, features_of, form_row, in_period  # noqa: E402
from 帯狙いの検証2027.cycles.h45_place_models import place_columns, place_scores  # noqa: E402
from 帯狙いの検証2027.cycles.h53_unified_models import FOLDER, unified_columns, unified_scores  # noqa: E402
from 帯狙いの検証2027.cycles.race_day_table import complete_races  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_horses import G_COLUMNS, period_names, variant_horses  # noqa: E402
from 帯狙いの検証2027.cycles.stage_forms import stage_form_gains  # noqa: E402

CURRENT, UNIFIED, ADDED = "今の段の点数（H37）", "統合したモデルの段の点数", "段の専用モデルを足した段の点数（H49）"
#: 形の名前 → 組の材料（列の名前, 着順の位置）。
FORMS = {CURRENT: [("s1", 0), ("s2", 1), ("s3", 2)], UNIFIED: [("n1", 0), ("n2", 1), ("n3", 2)], ADDED: [("s1", 0), ("p2", 1), ("p3", 2)]}
_PLACE = {"s2": place_columns("b2"), "s3": place_columns("b3")}
_UNIFIED = {"s1": unified_columns("u1"), "s2": unified_columns("u2"), "s3": unified_columns("u3")}
_STAGES = {"1着": "u1", "2着": "u2", "3着": "u3"}
_PERIODS = ("確かめる", "探す")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    frame = all_horses()
    joined = forward_trifecta(all_scores(frame))
    text = ["# H53 1着用・3着以内用・3着の段の専用を1つにまとめたモデルを、確定の3連単の市場に足す", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            "「今の形との差」は、今の段の点数（H37 の登録した形）との差。主な指標は、確かめる期間の「統合したモデルの段の点数」の行。", ""]
    for period in _PERIODS:
        text += [f"## 期間: {period}", "", pd.DataFrame([form_row(name, in_period(table, period), in_period(joined[CURRENT], period)) for name, table in joined.items()]).to_markdown(index=False), ""]
    text += ["## 段ごと（馬の単位）の上積み（基準 = その段で確定の単勝に指数を当てはめたもの）と、今の形との差", "", pd.DataFrame(horse_rows_by_stage(frame)).to_markdown(index=False), "",
             "## 統合したモデルの木の数と、段の指数（年ごと）", "",
             pd.DataFrame({year: json.loads((CACHE / FOLDER / f"{year}.json").read_text(encoding="utf-8")) for year in YEARS}).round(3).to_markdown(), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H53-統合モデルを3連単に.md").write_text("\n".join(text), encoding="utf-8", newline="\n")
    print("\n".join(text))


def all_horses() -> pd.DataFrame:
    """今の 10個・段の専用のモデル・統合したモデルの列が、全部の馬でそろったレースの馬の表。"""
    frame = variant_horses()
    for more in (place_scores(), unified_scores()):
        frame = frame.merge(more.drop(columns=["date"]), on=["race_id", "no"], how="left")
    columns = [*G_COLUMNS, *T_COLUMNS, *_PLACE["s2"], *_PLACE["s3"], *[column for columns in _UNIFIED.values() for column in columns]]
    frame = complete_races(frame, ["q_final", *columns])
    frame["year"] = frame["date"].dt.year
    return frame


def all_scores(frame: pd.DataFrame) -> pd.DataFrame:
    """馬ごとの、今の段の点数（s1〜s3）・専用のモデルを足した点数（p2・p3）・統合したモデルの点数（n1〜n3）。同じレースで作る。"""
    plain = build_stage_scores(frame.copy())
    added = build_stage_scores(frame.copy(), more=_PLACE).rename(columns={"s2": "p2", "s3": "p3"})[["race_id", "no", "p2", "p3"]]
    unified = build_stage_scores(frame.copy(), only=_UNIFIED).rename(columns={"s1": "n1", "s2": "n2", "s3": "n3"})[["race_id", "no", "n1", "n2", "n3"]]
    return plain.merge(added, on=["race_id", "no"], how="inner").merge(unified, on=["race_id", "no"], how="inner")


def forward_trifecta(scores: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """形の名前 → レースごとの表（組の重みは前の年の確定の板で決める。H37 と同じ）。"""
    cache = ComboYearCache(COMBOS, CACHE)
    tables: dict[str, list[pd.DataFrame]] = {name: [] for name in FORMS}
    previous = None
    for year in COMBO_YEARS:
        current = attach_scores(cache.load(year), scores, ["s1", "s2", "s3", "p2", "p3", "n1", "n2", "n3"])
        if previous is not None:
            for name, parts in FORMS.items():
                weights = ConditionalLogit().fit(features_of(previous, parts), previous[0].payout > 0, previous[0].starts[:-1], np.array([1.0, 1.0, 0.5, 0.5]))
                probability = ConditionalLogit.probability(features_of(current, parts), weights, current[0].starts[:-1])
                tables[name].append(race_rows(current[0], probability))
                print(year, name, [round(float(value), 2) for value in weights], flush=True)
        previous = current
    return {name: pd.concat(parts, ignore_index=True) for name, parts in tables.items()}


def horse_rows_by_stage(frame: pd.DataFrame) -> list[dict[str, object]]:
    plain, rows = [*G_COLUMNS, *T_COLUMNS], []
    for stage, head in _STAGES.items():
        table = stage_form_gains(frame, {CURRENT: plain, UNIFIED: unified_columns(head)}, (stage,))[stage]
        periods = period_names(table["date"])
        for period in _PERIODS:
            part = table[periods == period]
            gap = day_mean_interval((part[UNIFIED] - part[CURRENT]).to_numpy(), part["date"].to_numpy())
            rows.append({"段": stage, "期間": period, "レース": len(part), "今の形の上積み": round(float(part[CURRENT].mean()), 5), "統合の上積み": round(float(part[UNIFIED].mean()), 5),
                         "差": round(gap["平均"], 5), "90%の幅（下）": round(gap["90%の幅（下）"], 5), "90%の幅（上）": round(gap["90%の幅（上）"], 5), "片側のp": round(gap["片側のp"], 5)})
    return rows


if __name__ == "__main__":
    main()
