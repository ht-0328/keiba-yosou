"""入口 H45: 2着専用・3着専用の読み違いのモデルを足すと、2着・3着の段で今の形（1着用 ＋ 3着以内用）より当たるかを見る。元DB は読まない。

    uv run python research/帯狙いの検証2027/cycles/h45_place_specific.py

- 先に ``h45_place_models.py`` を動かしておく。
- 専用のモデルの作り方は2つ（A = 着順そのもの・B = 段）。探す期間の主な指標（2着の段と3着の段の、今の形との差の合計）で1つに決め、確かめる期間の値を主な指標にする。
- 段ごとの重みは、当てる年より前の年だけで決める。
出るもの（Git 対象外）: ``reports/帯狙い/2027検証/研究/H45-着順専用のモデル.md``
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from 帯狙いの検証2027.analysis.paths import CACHE, OUT  # noqa: E402
from 帯狙いの検証2027.cycles.day_bootstrap import day_mean_interval  # noqa: E402
from 帯狙いの検証2027.cycles.h27_family_variants import YEARS  # noqa: E402
from 帯狙いの検証2027.cycles.h29_finish_stages import T_COLUMNS  # noqa: E402
from 帯狙いの検証2027.cycles.h45_place_models import FOLDER, PLACES, place_columns, place_scores  # noqa: E402
from 帯狙いの検証2027.cycles.race_day_table import complete_races  # noqa: E402
from 帯狙いの検証2027.cycles.stacked_horses import G_COLUMNS, period_names, variant_horses  # noqa: E402
from 帯狙いの検証2027.cycles.stage_forms import stage_form_gains  # noqa: E402

CURRENT = "今の形（1着用5＋3着以内用5）"
#: 作り方の名前 → 列の頭の文字。
MAKERS = {"A 着順そのものを当てる": "a", "B 段を当てる": "b"}
_PLAIN = [*G_COLUMNS, *T_COLUMNS]
_SEARCH, _CONFIRM = "探す", "確かめる"
_PLACE_STAGES = {"2着": 2, "3着": 3}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    frame = variant_horses().merge(place_scores().drop(columns=["date"]), on=["race_id", "no"], how="left")
    frame = complete_races(frame, ["q_final", *_PLAIN, *[column for head in PLACES for column in place_columns(head)]])
    frame["year"] = frame["date"].dt.year
    stages = {stage: stage_form_gains(frame, stage_forms(place), (stage,))[stage] for stage, place in _PLACE_STAGES.items()}
    first = stage_form_gains(frame, first_forms(), ("1着",))["1着"]
    totals = primary_table(stages)
    search = totals[totals["period"] == _SEARCH]
    chosen = max(MAKERS, key=lambda name: float(search[name].mean()))
    text = ["# H45 2着専用・3着専用のモデル", "", "JV-Data 由来の値を含むため Git の対象外。", "",
            f"探す期間の主な指標で高いほうの作り方: **{chosen}**（これを確かめる期間の主な指標にする）", "",
            "## 主な指標: 専用のモデルを足した形の、今の形との差（2着の段と3着の段の合計。レースごと）", "",
            pd.DataFrame([primary_row(totals[totals["period"] == period], period, name) for period in (_CONFIRM, _SEARCH) for name in MAKERS]).to_markdown(index=False), "",
            "## 段ごと・形ごとの上積み（基準 = その段で確定の単勝に指数を当てはめたもの）と、今の形との差", "",
            pd.DataFrame([row for stage, table in {**stages, "1着": first}.items() for row in stage_rows(stage, table)]).to_markdown(index=False), "",
            "## 専用のモデルの木の数と、段の指数（年ごと）", "",
            pd.DataFrame({year: json.loads((CACHE / FOLDER / f"{year}.json").read_text(encoding="utf-8")) for year in YEARS}).round(3).to_markdown(), ""]
    out = OUT / "研究"
    out.mkdir(parents=True, exist_ok=True)
    (out / "H45-着順専用のモデル.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


def stage_forms(place: int) -> dict[str, list[str]]:
    """``place`` 着の段で比べる形（今の形・専用のモデルを足した形2つ・それぞれのモデルだけの形）。"""
    forms = {CURRENT: _PLAIN, "1着専用だけ": G_COLUMNS, "3着以内用だけ": T_COLUMNS}
    for name, head in MAKERS.items():
        forms[name] = [*_PLAIN, *place_columns(f"{head}{place}")]
        forms[f"{name}・専用だけ"] = place_columns(f"{head}{place}")
    return forms


def first_forms() -> dict[str, list[str]]:
    """1着の段で比べる形（今の形と、2着専用・3着専用を足した形）。"""
    forms = {CURRENT: _PLAIN, "1着専用だけ": G_COLUMNS, "3着以内用だけ": T_COLUMNS}
    for name, head in MAKERS.items():
        forms[name] = [*_PLAIN, *place_columns(f"{head}2"), *place_columns(f"{head}3")]
    return forms


def primary_table(stages: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """レースごとの、作り方ごとの「今の形との差の、2着の段と3着の段の合計」。列: race_id・date・period と作り方の名前。"""
    second, third = stages["2着"], stages["3着"].drop(columns=["date"])
    both = second.merge(third, on="race_id", suffixes=("_2", "_3"))
    table = both[["race_id", "date"]].copy()
    for name in MAKERS:
        table[name] = (both[f"{name}_2"] - both[f"{CURRENT}_2"]) + (both[f"{name}_3"] - both[f"{CURRENT}_3"])
    table["period"] = period_names(table["date"])
    return table


def primary_row(part: pd.DataFrame, period: str, name: str) -> dict[str, object]:
    gap = day_mean_interval(part[name].to_numpy(), part["date"].to_numpy())
    return {"期間": period, "作り方": name, "レース": len(part), "今の形との差（2着＋3着）": round(gap["平均"], 5), "90%の幅（下）": round(gap["90%の幅（下）"], 5),
            "90%の幅（上）": round(gap["90%の幅（上）"], 5), "片側のp": round(gap["片側のp"], 5)}


def stage_rows(stage: str, table: pd.DataFrame) -> list[dict[str, object]]:
    rows, periods = [], period_names(table["date"])
    for period in (_CONFIRM, _SEARCH):
        part = table[periods == period]
        for name in [column for column in table.columns if column not in ("race_id", "date")]:
            gap = day_mean_interval((part[name] - part[CURRENT]).to_numpy(), part["date"].to_numpy())
            rows.append({"段": stage, "期間": period, "形": name, "レース": len(part), "上積み": round(float(part[name].mean()), 5), "今の形との差": round(gap["平均"], 5),
                         "片側のp": round(gap["片側のp"], 5)})
    return rows


if __name__ == "__main__":
    main()
